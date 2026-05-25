"""
Places router — place details, saved places.
"""
from fastapi import APIRouter, HTTPException, Depends
from bson import ObjectId
from database import get_db
from config import get_settings
from schemas.api import (
    PlaceDetailResponse, SavePlaceRequest,
    SavedPlaceResponse, MessageResponse, PlaceCardResponse
)
from middleware.auth import get_current_user, get_optional_user
from services.ai_service import generate_vibe_scores
from services.routing_service import get_weather
from services.geocoding_service import fetch_place_by_osm_id, fetch_ola_place_details

router = APIRouter(prefix="/api/places", tags=["places"])


@router.get("/{place_id}", response_model=PlaceDetailResponse)
async def get_place_detail(
    place_id: str,
    current_user: dict | None = Depends(get_optional_user)
):
    """
    Get full place details by OSM ID or MongoDB ID.
    Generates vibe scores if not cached.
    """
    db = get_db()

    # Try MongoDB first (enriched places)
    place = None
    if ObjectId.is_valid(place_id):
        place = await db.places.find_one({"_id": ObjectId(place_id)})

    if not place:
        # Try by OSM ID
        place = await db.places.find_one({"osm_id": place_id})

    if not place:
        ola_key = getattr(get_settings(), "ola_maps_api_key", "") or ""

        # For Ola-sourced places (id starts with "ola/"), fetch directly from Ola Place Details
        if place_id.startswith("ola/") and ola_key:
            ola_details = await fetch_ola_place_details(place_id, ola_key)
            if ola_details:
                # We need lat/lng — they won't be in place details; try to get from search store
                # For now, create a minimal place dict so the page can render
                place = {
                    "_id": None,
                    "name": place_id,  # will be overridden if details has name
                    "place_type": "place",
                    "address": ola_details.get("address", ""),
                    "location": {"coordinates": [0, 0]},
                    "tags": [],
                    "amenities": [],
                    "phone": ola_details.get("phone"),
                    "website": ola_details.get("website"),
                    "opening_hours": ola_details.get("opening_hours"),
                    "description": ola_details.get("description"),
                    "images": ola_details.get("images", []),
                    "rating": ola_details.get("rating"),
                    "rating_count": ola_details.get("rating_count", 0),
                    "osm_id": place_id,
                    "_is_osm_fallback": True,
                }

        # Fallback: fetch live from Overpass if this looks like an OSM ID (e.g. 'node/8188054630')
        if not place and "/" in place_id and not place_id.startswith("ola/"):
            osm_data = await fetch_place_by_osm_id(place_id)
            if osm_data:
                place = {
                    "_id": None,
                    "name": osm_data["name"],
                    "place_type": osm_data["place_type"],
                    "address": osm_data.get("address", ""),
                    "location": {"coordinates": [osm_data["lng"], osm_data["lat"]]},
                    "tags": osm_data.get("tags", []),
                    "amenities": osm_data.get("amenities", []),
                    "phone": osm_data.get("phone"),
                    "website": osm_data.get("website"),
                    "opening_hours": osm_data.get("opening_hours"),
                    "description": osm_data.get("description"),
                    "images": [],
                    "osm_id": place_id,
                    "_is_osm_fallback": True,
                }
                # Enrich OSM place with Ola Place Details if it has an Ola place_id in its tags
                # (not applicable for pure OSM IDs, but keep door open for future)

        if not place:
            raise HTTPException(status_code=404, detail="Place not found")

    # Load vibe scores
    # For OSM fallback places (_id is None), look up by osm_id instead
    is_osm_fallback = place.get("_is_osm_fallback", False)
    place_key = place.get("osm_id") if is_osm_fallback else str(place["_id"])
    vibe_doc = await db.vibe_scores.find_one({
        "osm_id" if is_osm_fallback else "place_id": place_key
    })
    vibe = None
    if vibe_doc:
        from schemas.api import VibeScoreSchema
        vibe = VibeScoreSchema(**{k: vibe_doc[k] for k in VibeScoreSchema.model_fields if k in vibe_doc})

    if not vibe:
        vibe = await generate_vibe_scores(
            place_name=place["name"],
            place_type=place.get("place_type", ""),
            tags=place.get("tags", []),
            amenities=place.get("amenities", []),
        )

    # Check if saved by this user
    is_saved = False
    if current_user:
        saved = await db.saved_places.find_one({
            "user_id": current_user["sub"],
            "place_id": place_key
        })
        is_saved = saved is not None

    loc = place.get("location", {}).get("coordinates", [0, 0])

    return PlaceDetailResponse(
        id=place.get("osm_id") if is_osm_fallback else str(place["_id"]),
        name=place["name"],
        description=place.get("description"),
        place_type=place.get("place_type", ""),
        address=place.get("address", ""),
        lat=loc[1] if len(loc) > 1 else 0,
        lng=loc[0],
        tags=place.get("tags", []),
        rating=place.get("rating"),
        rating_count=place.get("rating_count", 0),
        phone=place.get("phone"),
        website=place.get("website"),
        images=place.get("images", []),
        amenities=place.get("amenities", []),
        opening_hours=place.get("opening_hours"),
        vibe_scores=vibe,
        is_saved=is_saved,
    )


# ── Saved Places ─────────────────────────────────────────────────────────────

saved_router = APIRouter(prefix="/api/saved", tags=["saved"])


@saved_router.post("", response_model=MessageResponse, status_code=201)
async def save_place(req: SavePlaceRequest, current_user: dict = Depends(get_current_user)):
    db = get_db()
    try:
        await db.saved_places.insert_one({
            "user_id": current_user["sub"],
            "place_id": req.place_id,
            "note": req.note,
            "visited": False,
        })
        return MessageResponse(message="Place saved")
    except Exception:
        raise HTTPException(status_code=409, detail="Place already saved")


@saved_router.delete("/{place_id}", response_model=MessageResponse)
async def unsave_place(place_id: str, current_user: dict = Depends(get_current_user)):
    db = get_db()
    result = await db.saved_places.delete_one({
        "user_id": current_user["sub"],
        "place_id": place_id,
    })
    if result.deleted_count == 0:
        raise HTTPException(status_code=404, detail="Saved place not found")
    return MessageResponse(message="Place removed from saved")


@saved_router.get("", response_model=list[SavedPlaceResponse])
async def get_saved_places(current_user: dict = Depends(get_current_user)):
    db = get_db()
    cursor = db.saved_places.find({"user_id": current_user["sub"]}).sort("created_at", -1)
    saved = await cursor.to_list(length=100)
    return [
        SavedPlaceResponse(
            id=str(s["_id"]),
            place_id=s["place_id"],
            note=s.get("note"),
            visited=s.get("visited", False),
            created_at=s.get("created_at"),
        )
        for s in saved
    ]

# ── Photo proxy ───────────────────────────────────────────────────────────────
# Ola photo URLs require the API key and block direct browser requests via CORS.
# This endpoint proxies the image bytes so the frontend can display them safely.

from fastapi.responses import Response as FastAPIResponse
import httpx as _httpx

photo_router = APIRouter(prefix="/api/photos", tags=["photos"])

@photo_router.get("/proxy")
async def proxy_photo(photo_reference: str, maxwidth: int = 800):
    """Proxy an Ola Maps photo so the browser avoids CORS issues."""
    ola_key = getattr(get_settings(), "ola_maps_api_key", "") or ""
    if not ola_key:
        raise HTTPException(status_code=503, detail="Photos not configured")
    url = (
        f"https://api.olamaps.io/places/v1/photos"
        f"?photo_reference={photo_reference}&maxwidth={maxwidth}&api_key={ola_key}"
    )
    async with _httpx.AsyncClient(timeout=10, follow_redirects=True) as client:
        resp = await client.get(url)
        if resp.status_code != 200:
            raise HTTPException(status_code=resp.status_code, detail="Photo unavailable")
    return FastAPIResponse(
        content=resp.content,
        media_type=resp.headers.get("content-type", "image/jpeg"),
        headers={"Cache-Control": "public, max-age=86400"},
    )