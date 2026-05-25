"""
Place recommendation engine.
Orchestrates: geocoding → vibe scoring → weather adjustments → ranking.
"""
import math
import structlog
from database import get_db
from config import get_settings
from schemas.api import (
    SearchRequest, SearchResponse, VibeIntent,
    PlaceCardResponse, VibeScoreSchema
)
from services.ai_service import extract_intent, generate_vibe_scores, compute_vibe_match
from services.geocoding_service import search_places_nearby, ola_distance_matrix
from services.routing_service import get_weather, weather_boosts_indoor, weather_boosts_outdoor

logger = structlog.get_logger()


async def search_places(req: SearchRequest, user_id: str | None = None) -> SearchResponse:
    """
    Main search pipeline:
    1. Extract structured intent from natural language
    2. Find candidate places via Ola Maps
    3. Load/compute vibe scores (cached in DB)
    4. Enrich with road distances via Ola Distance Matrix
    5. Apply weather adjustments
    6. Rank by vibe match score (with road-distance penalty)
    7. Persist places + search history, return ranked results
    """
    db = get_db()
    settings = get_settings()
    ola_key = getattr(settings, "ola_maps_api_key", "") or ""

    # Step 1: AI intent extraction
    intent = await extract_intent(req.query)
    logger.info("Intent extracted", query=req.query, intent=intent.model_dump())

    # Step 2: Find candidates (Ola Maps)
    raw_places = await search_places_nearby(
        lat=req.lat, lng=req.lng,
        intent=intent,
        radius_m=int(req.radius_km * 1000),
        limit=req.limit * 2,  # get more candidates for better ranking
    )

    # Step 3: Get weather for adjustment
    try:
        weather = await get_weather(req.lat, req.lng)
    except Exception:
        weather = None

    # Step 4: Enrich with road distances via Ola Distance Matrix (batch call)
    if ola_key and raw_places:
        try:
            raw_places = await ola_distance_matrix(req.lat, req.lng, raw_places, ola_key)
            logger.info("Distance matrix enriched", count=len(raw_places))
        except Exception as e:
            logger.warning("Distance matrix failed, using haversine fallback", error=str(e))

    # Step 5: Score and rank
    scored = []
    for place_data in raw_places:
        # Load cached vibe scores from DB, or generate with AI
        vibe = await _get_or_create_vibe_scores(place_data, db)

        # Apply weather preference adjustments
        if weather:
            vibe = _apply_weather_adjustment(vibe, weather, place_data)

        # Compute match score
        match_score = compute_vibe_match(intent, vibe)

        # Use road distance if available, else haversine
        if "road_distance_km" in place_data:
            dist_km = place_data["road_distance_km"]
            road_duration_min = place_data.get("road_duration_min")
        else:
            dist_km = haversine(req.lat, req.lng, place_data["lat"], place_data["lng"])
            road_duration_min = None

        distance_penalty = min(20, dist_km * 2)  # max 20 point penalty
        final_score = max(0, match_score - distance_penalty)

        scored.append({
            "place_data":        place_data,
            "vibe":              vibe,
            "match_score":       round(final_score, 1),
            "distance_km":       round(dist_km, 2),
            "road_duration_min": road_duration_min,
        })

    # Sort by match score descending
    scored.sort(key=lambda x: x["match_score"], reverse=True)
    top = scored[:req.limit]

    # Step 6: Build response and persist places to DB
    place_cards = []
    for item in top:
        pd = item["place_data"]
        # Use Ola place_id as canonical ID, fall back to name
        place_id = pd.get("place_id") or pd.get("osm_id") or pd["name"]

        card = PlaceCardResponse(
            id=place_id,
            name=pd["name"],
            place_type=pd["place_type"],
            address=pd["address"],
            lat=pd["lat"],
            lng=pd["lng"],
            tags=pd.get("tags", []),
            rating=pd.get("rating"),
            vibe_scores=item["vibe"],
            vibe_match_score=item["match_score"],
            distance_km=item["distance_km"],
            thumbnail=None,
        )
        place_cards.append(card)

        # Upsert place into DB — acts as a local cache so Ola isn't called
        # redundantly and places are available for future offline lookups.
        try:
            await db.places.update_one(
                {"place_id": place_id},
                {"$set": {
                    "place_id":     place_id,
                    "name":         pd["name"],
                    "place_type":   pd["place_type"],
                    "address":      pd["address"],
                    "location":     {"type": "Point", "coordinates": [pd["lng"], pd["lat"]]},
                    "tags":         pd.get("tags", []),
                    "rating":       pd.get("rating"),
                    "rating_count": pd.get("rating_count", 0),
                    "amenities":    pd.get("amenities", []),
                    "source":       "ola",
                }},
                upsert=True,
            )
        except Exception as e:
            logger.warning("Failed to upsert place", place_id=place_id, error=str(e))

    # Persist search history (logged-in users only)
    if user_id:
        await db.search_history.insert_one({
            "user_id":      user_id,
            "query":        req.query,
            "intent":       intent.model_dump(),
            "result_count": len(place_cards),
            "lat":          req.lat,
            "lng":          req.lng,
        })

    return SearchResponse(
        query=req.query,
        intent=intent,
        places=place_cards,
        total=len(place_cards),
        weather=weather,
    )


async def _get_or_create_vibe_scores(place_data: dict, db) -> VibeScoreSchema:
    """Load cached vibe scores from DB, or generate them with AI."""
    # Use Ola place_id as cache key (osm_id kept for legacy compatibility)
    place_id = place_data.get("place_id") or place_data.get("osm_id")
    if place_id:
        cached = await db.vibe_scores.find_one({"place_id": place_id})
        if cached:
            return VibeScoreSchema(**{k: cached[k] for k in VibeScoreSchema.model_fields if k in cached})

    # Cache miss — generate scores via AI
    vibe = await generate_vibe_scores(
        place_name=place_data["name"],
        place_type=place_data["place_type"],
        tags=place_data.get("tags", []),
        description=place_data.get("description") or "",
        amenities=place_data.get("amenities", []),
    )

    # Persist so the same place never regenerates scores
    if place_id:
        await db.vibe_scores.update_one(
            {"place_id": place_id},
            {"$set": {**vibe.model_dump(), "place_id": place_id}},
            upsert=True,
        )
    return vibe


def _apply_weather_adjustment(
    vibe: VibeScoreSchema,
    weather: dict,
    place_data: dict,
) -> VibeScoreSchema:
    """Adjust vibe scores based on current weather conditions."""
    adjusted = vibe.model_copy()
    place_type = place_data.get("place_type", "")

    # Rain boosts indoor cozy places
    if weather.get("is_raining"):
        if place_type in ("cafe", "library", "workspace", "bookshop"):
            adjusted.calmness_score = min(100, vibe.calmness_score + 10)
            adjusted.focus_score = min(100, vibe.focus_score + 5)
        if place_type == "park":
            adjusted.calmness_score = max(0, vibe.calmness_score - 20)

    # Sunny boosts outdoor spaces
    if weather.get("is_sunny"):
        if place_type == "park":
            adjusted.calmness_score = min(100, vibe.calmness_score + 15)
            adjusted.creativity_score = min(100, vibe.creativity_score + 10)

    return adjusted


def haversine(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    """Calculate straight-line distance in km between two lat/lng points."""
    R = 6371
    dlat = math.radians(lat2 - lat1)
    dlng = math.radians(lng2 - lng1)
    a = (math.sin(dlat / 2) ** 2
         + math.cos(math.radians(lat1))
         * math.cos(math.radians(lat2))
         * math.sin(dlng / 2) ** 2)
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))