"""
Place search service — Ola Maps (primary) + Overpass OSM (fallback) + Nominatim (last resort).

Ola Maps free tier: 500,000 API calls/month, no credit card needed.
Excellent India coverage for retail shops, restaurants, cafes, etc.

Add to your .env:
    OLA_MAPS_API_KEY=your_key_here
"""
import os
from config import get_settings
import httpx
import structlog
from tenacity import retry, stop_after_attempt, wait_fixed
from schemas.api import VibeIntent

logger = structlog.get_logger()

NOMINATIM_BASE  = "https://nominatim.openstreetmap.org"
OLA_MAPS_BASE   = "https://api.olamaps.io/places/v1"
HEADERS = {"User-Agent": "VibeMap/1.0 (contact@vibemap.app)"}


# ── Ola Maps category/keyword mappings ───────────────────────────────────────

PLACE_TYPE_TO_OLA_KEYWORD = {
    "cafe":        "cafe",
    "restaurant":  "restaurant",
    "bar":         "bar",
    "library":     "library",
    "park":        "park",
    "workspace":   "coworking space",
    "museum":      "museum",
    "gallery":     "art gallery",
    "stationery":  "stationery shop",
    "supermarket": "supermarket",
    "convenience": "convenience store",
    "pharmacy":    "pharmacy",
    "bakery":      "bakery",
    "bookshop":    "bookstore",
    "electronics": "electronics store",
    "clothes":     "clothing store",
    "hardware":    "hardware store",
    "mall":        "shopping mall",
    "shop":        "shop",
}

OLA_TYPE_TO_PLACE_TYPE = {
    "cafe": "cafe", "coffee_shop": "cafe", "coffee": "cafe",
    "restaurant": "restaurant", "fast_food": "restaurant", "food": "restaurant",
    "bar": "bar", "pub": "bar",
    "library": "library",
    "park": "park", "garden": "park",
    "coworking_space": "workspace",
    "museum": "museum",
    "art_gallery": "gallery", "gallery": "gallery",
    "stationery": "stationery",
    "supermarket": "supermarket", "grocery": "supermarket",
    "convenience_store": "convenience", "convenience": "convenience",
    "pharmacy": "pharmacy", "chemist": "pharmacy",
    "bakery": "bakery",
    "book_store": "bookshop", "bookstore": "bookshop", "books": "bookshop",
    "electronics_store": "electronics", "electronics": "electronics",
    "clothing_store": "clothes", "clothes": "clothes",
    "hardware_store": "hardware", "hardware": "hardware",
    "shopping_mall": "mall", "mall": "mall",
}


# ── Main entry point ──────────────────────────────────────────────────────────

async def search_places_nearby(
    lat: float,
    lng: float,
    intent: VibeIntent,
    radius_m: int = 5000,
    limit: int = 20,
) -> list[dict]:
    """
    Search for places near a coordinate.
    Priority: Ola Maps Text Search → Ola Maps Nearby → Overpass OSM → Nominatim
    """
    place_types = intent.place_types or _infer_place_types(intent)
    logger.info("Searching places", place_types=place_types, lat=lat, lng=lng)

    results = []

    ola_key = get_settings().ola_maps_api_key or os.environ.get("OLA_MAPS_API_KEY", "")
    if ola_key:
        # 1. Ola Maps Text Search — best for natural language / specific shop types
        try:
            results = await _ola_text_search(ola_key, lat, lng, place_types, intent, radius_m, limit)
            logger.info("Ola Maps text search results", count=len(results))
        except Exception as e:
            logger.warning("Ola Maps text search failed, trying nearby", error=str(e))

        # 2. Ola Maps Nearby Search — fallback within Ola
        if not results:
            try:
                results = await _ola_nearby_search(ola_key, lat, lng, place_types, radius_m, limit)
                logger.info("Ola Maps nearby search results", count=len(results))
            except Exception as e:
                logger.warning("Ola Maps nearby search failed, falling back to OSM", error=str(e))
    else:
        logger.warning("OLA_MAPS_API_KEY not set — skipping Ola Maps, falling back to OSM")

    # 3. Overpass OSM fallback
    if not results:
        logger.info("Falling back to Overpass OSM")
        results = await _overpass_search_multi(lat, lng, place_types, radius_m, limit)
        logger.info("Overpass results", count=len(results))

    # 4. Nominatim text search — last resort
    if not results:
        logger.info("Falling back to Nominatim text search")
        keyword = place_types[0].replace("_", " ") if place_types else intent.purpose
        results = await _nominatim_text_search(lat, lng, keyword, radius_m, limit)
        logger.info("Nominatim results", count=len(results))

    # Deduplicate by name
    seen, unique = set(), []
    for p in results:
        key = p.get("osm_id") or p["name"]
        if key not in seen:
            seen.add(key)
            unique.append(p)

    return unique[:limit]


# ── Ola Maps Text Search ──────────────────────────────────────────────────────

@retry(stop=stop_after_attempt(2), wait=wait_fixed(1))
async def _ola_text_search(
    api_key: str,
    lat: float,
    lng: float,
    place_types: list[str],
    intent: VibeIntent,
    radius_m: int,
    limit: int,
) -> list[dict]:
    """
    Use Ola Maps Text Search for natural language queries.
    Tries both /textsearch and /autocomplete endpoints for best coverage.
    """
    all_results = []

    async with httpx.AsyncClient(timeout=15) as client:
        for place_type in place_types[:3]:
            keyword = PLACE_TYPE_TO_OLA_KEYWORD.get(place_type, place_type)

            # Try textsearch first, then autocomplete as fallback
            endpoints_and_params = [
                (
                    f"{OLA_MAPS_BASE}/textsearch",
                    {
                        "input":    keyword,
                        "location": f"{lat},{lng}",
                        "radius":   radius_m,
                        "api_key":  api_key,
                    },
                ),
                (
                    f"{OLA_MAPS_BASE}/autocomplete",
                    {
                        "input":    keyword,
                        "location": f"{lat},{lng}",
                        "origin":   f"{lat},{lng}",
                        "radius":   radius_m,
                        "strictbounds": True,
                        "api_key":  api_key,
                    },
                ),
            ]

            for url, params in endpoints_and_params:
                try:
                    resp = await client.get(url, params=params)
                    logger.info("Ola API response", url=url, status=resp.status_code, place_type=place_type)

                    if resp.status_code != 200:
                        logger.warning("Ola API non-200", status=resp.status_code, body=resp.text[:300])
                        continue

                    data = resp.json()
                    logger.info("Ola API raw keys", keys=list(data.keys()), place_type=place_type)

                    # Ola Maps may return predictions (autocomplete) or results (textsearch)
                    items = data.get("predictions") or data.get("results") or []
                    logger.info("Ola API items count", count=len(items), place_type=place_type)

                    for item in items:
                        parsed = _parse_ola_prediction(item, place_type)
                        if parsed:
                            # Filter out results that are outside the requested radius
                            # (autocomplete ignores strictbounds for places far away)
                            import math
                            dlat = math.radians(parsed["lat"] - lat)
                            dlng = math.radians(parsed["lng"] - lng)
                            a = math.sin(dlat/2)**2 + math.cos(math.radians(lat)) * math.cos(math.radians(parsed["lat"])) * math.sin(dlng/2)**2
                            dist_m = 6371000 * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
                            if dist_m <= radius_m:
                                all_results.append(parsed)
                            else:
                                logger.info("Filtered out out-of-radius result", name=parsed["name"], dist_km=round(dist_m/1000, 1))

                    if all_results:
                        break  # got results from this endpoint, skip autocomplete fallback

                except Exception as e:
                    logger.warning("Ola search endpoint failed", url=url, place_type=place_type, error=str(e))
                    continue

            if len(all_results) >= limit:
                break

    return all_results


# ── Ola Maps Nearby Search ────────────────────────────────────────────────────

@retry(stop=stop_after_attempt(2), wait=wait_fixed(1))
async def _ola_nearby_search(
    api_key: str,
    lat: float,
    lng: float,
    place_types: list[str],
    radius_m: int,
    limit: int,
) -> list[dict]:
    """
    Use Ola Maps Nearby Search API with category-based filtering.
    """
    all_results = []

    async with httpx.AsyncClient(timeout=15) as client:
        for place_type in place_types[:3]:
            params = {
                "layers":   "venue",
                "location": f"{lat},{lng}",
                "radius":   min(radius_m, 10000),
                "limit":    min(limit, 20),
                "api_key":  api_key,
            }
            try:
                resp = await client.get(f"{OLA_MAPS_BASE}/nearbysearch", params=params)
                resp.raise_for_status()
                data = resp.json()

                for place in data.get("predictions", []) or data.get("results", []):
                    parsed = _parse_ola_prediction(place, place_type)
                    if parsed:
                        all_results.append(parsed)

                if len(all_results) >= limit:
                    break
            except Exception as e:
                logger.warning("Ola nearby search failed for type", place_type=place_type, error=str(e))
                continue

    return all_results


def _parse_ola_prediction(prediction: dict, fallback_place_type: str = "place") -> dict | None:
    """Parse an Ola Maps prediction/result into VibeMap's standard place dict."""
    name = prediction.get("name") or prediction.get("structured_formatting", {}).get("main_text")
    if not name:
        return None

    geometry = prediction.get("geometry", {})
    location = geometry.get("location", {})
    lat = location.get("lat") or location.get("latitude")
    lng = location.get("lng") or location.get("longitude")

    # Some endpoints return coordinates at top level
    if lat is None:
        lat = prediction.get("lat") or prediction.get("latitude")
    if lng is None:
        lng = prediction.get("lng") or prediction.get("longitude") or prediction.get("lon")

    if lat is None or lng is None:
        return None

    # Resolve place type from Ola's types list
    ola_types = prediction.get("types", [])
    place_type = fallback_place_type
    for t in ola_types:
        if t in OLA_TYPE_TO_PLACE_TYPE:
            place_type = OLA_TYPE_TO_PLACE_TYPE[t]
            break

    # Address
    address = (
        prediction.get("formatted_address") or
        prediction.get("vicinity") or
        prediction.get("structured_formatting", {}).get("secondary_text") or
        "Address not available"
    )

    tags = []
    if ola_types:
        tags.append(ola_types[0].replace("_", " "))

    place_id = prediction.get("place_id") or prediction.get("fsq_id") or f"ola_{lat:.5f}_{lng:.5f}"

    return {
        "osm_id":        f"ola/{place_id}",
        "name":          name,
        "place_type":    place_type,
        "lat":           float(lat),
        "lng":           float(lng),
        "address":       address,
        "tags":          tags,
        "amenities":     [],
        "phone":         prediction.get("international_phone_number") or prediction.get("phone"),
        "website":       prediction.get("website"),
        "opening_hours": {"raw": prediction["opening_hours"]["weekday_text"]}
                         if prediction.get("opening_hours") else None,
        "description":   None,
        "rating":        prediction.get("rating"),
        "source":        "ola_maps",
    }


# ── Overpass OSM fallback ─────────────────────────────────────────────────────

OSM_QUERIES = {
    "cafe":        [("amenity", "cafe")],
    "restaurant":  [("amenity", "restaurant"), ("amenity", "fast_food")],
    "bar":         [("amenity", "bar"), ("amenity", "pub")],
    "library":     [("amenity", "library")],
    "park":        [("leisure", "park"), ("leisure", "garden")],
    "workspace":   [("amenity", "coworking_space")],
    "museum":      [("tourism", "museum")],
    "gallery":     [("tourism", "gallery")],
    "stationery":  [("shop", "stationery")],
    "supermarket": [("shop", "supermarket"), ("shop", "convenience")],
    "convenience": [("shop", "convenience"), ("shop", "general")],
    "pharmacy":    [("amenity", "pharmacy"), ("shop", "chemist")],
    "bakery":      [("shop", "bakery")],
    "bookshop":    [("shop", "books"), ("shop", "bookshop")],
    "electronics": [("shop", "electronics"), ("shop", "mobile_phone")],
    "clothes":     [("shop", "clothes")],
    "hardware":    [("shop", "hardware")],
    "mall":        [("shop", "mall"), ("shop", "department_store")],
    "shop":        [("shop", "supermarket"), ("shop", "convenience"), ("shop", "general")],
}

OSM_TO_PLACE_TYPE = {
    "cafe": "cafe", "coffee_shop": "cafe",
    "restaurant": "restaurant", "fast_food": "restaurant", "food_court": "restaurant",
    "bar": "bar", "pub": "bar",
    "library": "library",
    "park": "park", "garden": "park",
    "coworking_space": "workspace",
    "museum": "museum",
    "gallery": "gallery", "art_gallery": "gallery",
    "stationery": "stationery",
    "supermarket": "supermarket", "convenience": "convenience", "general": "convenience",
    "pharmacy": "pharmacy", "chemist": "pharmacy",
    "bakery": "bakery",
    "books": "bookshop", "bookshop": "bookshop",
    "electronics": "electronics", "mobile_phone": "electronics",
    "clothes": "clothes", "fashion": "clothes",
    "hardware": "hardware",
    "mall": "mall", "department_store": "mall",
}


async def _overpass_search_multi(
    lat: float,
    lng: float,
    place_types: list[str],
    radius_m: int,
    limit: int,
) -> list[dict]:
    tag_pairs = []
    for pt in place_types:
        tag_pairs.extend(OSM_QUERIES.get(pt, [("amenity", pt)]))

    results = []
    async with httpx.AsyncClient(timeout=20) as client:
        for tag_key, tag_val in tag_pairs[:4]:
            places = await _overpass_query(client, lat, lng, tag_key, tag_val, radius_m)
            results.extend(places)
            if len(results) >= limit:
                break
    return results


async def _overpass_query(
    client: httpx.AsyncClient,
    lat: float,
    lng: float,
    tag_key: str,
    tag_val: str,
    radius_m: int,
) -> list[dict]:
    query = f"""
    [out:json][timeout:15];
    (
      node["{tag_key}"="{tag_val}"](around:{radius_m},{lat},{lng});
      way["{tag_key}"="{tag_val}"](around:{radius_m},{lat},{lng});
    );
    out center body;
    """
    try:
        response = await client.post(
            "https://overpass-api.de/api/interpreter",
            data={"data": query},
            headers=HEADERS,
        )
        response.raise_for_status()
        data = response.json()
        return [
            _parse_osm_element(el)
            for el in data.get("elements", [])
            if el.get("tags", {}).get("name")
        ]
    except Exception as e:
        logger.warning("Overpass query failed", tag=f"{tag_key}={tag_val}", error=str(e))
        return []


def _parse_osm_element(el: dict) -> dict:
    tags = el.get("tags", {})
    amenity = (
        tags.get("amenity") or tags.get("leisure") or
        tags.get("shop") or tags.get("tourism") or "place"
    )
    center = el.get("center", {})
    lat = center.get("lat") if center else el.get("lat", 0)
    lng = center.get("lon") if center else el.get("lon", 0)

    address_parts = [
        tags.get("addr:housenumber", ""),
        tags.get("addr:street", ""),
        tags.get("addr:city", ""),
    ]
    address = ", ".join(p for p in address_parts if p) or "Address not available"

    feature_tags = []
    for k, label in [
        ("wifi", "wifi"), ("outdoor_seating", "outdoor seating"),
        ("air_conditioning", "air conditioned"), ("takeaway", "takeaway"),
    ]:
        if tags.get(k) == "yes":
            feature_tags.append(label)
    if amenity:
        feature_tags.append(amenity.replace("_", " "))

    amenities = []
    if tags.get("wifi") in ("yes", "free"):
        amenities.append("Free WiFi")
    if tags.get("outdoor_seating") == "yes":
        amenities.append("Outdoor Seating")
    if tags.get("air_conditioning") == "yes":
        amenities.append("Air Conditioning")
    if tags.get("wheelchair") == "yes":
        amenities.append("Wheelchair Accessible")

    return {
        "osm_id":        f"{el['type']}/{el['id']}",
        "name":          tags.get("name", "Unknown Place"),
        "place_type":    OSM_TO_PLACE_TYPE.get(amenity, amenity),
        "lat":           lat,
        "lng":           lng,
        "address":       address,
        "tags":          feature_tags,
        "amenities":     amenities,
        "phone":         tags.get("phone") or tags.get("contact:phone"),
        "website":       tags.get("website") or tags.get("contact:website"),
        "opening_hours": {"raw": tags["opening_hours"]} if tags.get("opening_hours") else None,
        "description":   tags.get("description"),
        "rating":        None,
        "source":        "overpass",
    }


# ── Nominatim text search — last resort ──────────────────────────────────────

@retry(stop=stop_after_attempt(2), wait=wait_fixed(1))
async def _nominatim_text_search(
    lat: float,
    lng: float,
    keyword: str,
    radius_m: int,
    limit: int,
) -> list[dict]:
    delta = radius_m / 111_000
    viewbox = f"{lng - delta},{lat - delta},{lng + delta},{lat + delta}"

    async with httpx.AsyncClient(timeout=10) as client:
        try:
            resp = await client.get(
                f"{NOMINATIM_BASE}/search",
                params={
                    "q":              keyword,
                    "format":         "json",
                    "limit":          limit,
                    "viewbox":        viewbox,
                    "bounded":        1,
                    "addressdetails": 1,
                },
                headers=HEADERS,
            )
            data = resp.json()
            return [_parse_nominatim_result(r) for r in data if r.get("display_name")]
        except Exception as e:
            logger.warning("Nominatim text search failed", keyword=keyword, error=str(e))
            return []


def _parse_nominatim_result(r: dict) -> dict:
    addr = r.get("address", {})
    name = (
        addr.get("shop") or addr.get("amenity") or
        r.get("display_name", "").split(",")[0]
    )
    place_type = r.get("type") or r.get("class") or "place"
    address_parts = [
        addr.get("house_number", ""),
        addr.get("road", ""),
        addr.get("city") or addr.get("town") or addr.get("village", ""),
    ]
    address = ", ".join(p for p in address_parts if p) or r.get("display_name", "")
    return {
        "osm_id":        f"nominatim/{r.get('osm_type', 'node')}/{r.get('osm_id', r.get('place_id'))}",
        "name":          name,
        "place_type":    place_type,
        "lat":           float(r.get("lat", 0)),
        "lng":           float(r.get("lon", 0)),
        "address":       address,
        "tags":          [place_type],
        "amenities":     [],
        "phone":         None,
        "website":       None,
        "opening_hours": None,
        "description":   None,
        "rating":        None,
        "source":        "nominatim",
    }


# ── Intent inference ──────────────────────────────────────────────────────────

def _infer_place_types(intent: VibeIntent) -> list[str]:
    """Infer place types from intent when Gemini didn't populate place_types."""
    purpose = intent.purpose.lower()
    ambience = " ".join(intent.ambience).lower()
    combined = purpose + " " + ambience

    types = []

    if any(kw in combined for kw in ["coffee", "cafe", "latte", "espresso"]):
        types.append("cafe")
    if any(kw in combined for kw in ["library", "study", "focus", "deep work"]):
        types.extend(["library", "cafe"])
    if any(kw in combined for kw in [
        "park", "nature", "outdoor", "outside", "fresh air", "relax",
        "sun", "sunny", "peaceful", "garden", "green", "walk", "picnic",
    ]):
        types.append("park")
    if any(kw in combined for kw in ["work", "code", "laptop", "cowork", "productive"]):
        types.extend(["cafe", "workspace", "library"])
    if any(kw in combined for kw in ["social", "friend", "group", "meet", "chat"]):
        types.extend(["cafe", "restaurant", "bar"])
    if any(kw in combined for kw in ["eat", "food", "lunch", "dinner", "meal"]):
        types.append("restaurant")
    if any(kw in combined for kw in ["drink", "beer", "pub", "bar"]):
        types.append("bar")
    if any(kw in combined for kw in ["stationery", "pen", "notebook", "office supply"]):
        types.append("stationery")
    if any(kw in combined for kw in ["grocery", "groceries", "vegetable", "fruit", "kirana"]):
        types.append("supermarket")
    if any(kw in combined for kw in ["pharmacy", "medicine", "medical", "drug", "chemist"]):
        types.append("pharmacy")
    if any(kw in combined for kw in ["bakery", "bread", "pastry", "cake"]):
        types.append("bakery")
    if any(kw in combined for kw in ["book", "bookshop", "bookstore"]):
        types.append("bookshop")
    if any(kw in combined for kw in ["clothes", "clothing", "fashion", "dress"]):
        types.append("clothes")
    if any(kw in combined for kw in ["electronics", "phone", "gadget"]):
        types.append("electronics")
    if any(kw in combined for kw in ["hardware", "tools", "diy", "paint"]):
        types.append("hardware")
    if any(kw in combined for kw in ["mall", "shopping center", "shopping centre"]):
        types.append("mall")
    if any(kw in combined for kw in [
        "shop", "shopping", "buy", "purchase", "store", "market", "supplies", "supply",
    ]) and not types:
        types.append("shop")

    if intent.indoor_outdoor == "outdoor":
        types.append("park")

    if not types:
        types = ["cafe", "library", "park"]

    return list(dict.fromkeys(types))


# ── Geocoding utilities ───────────────────────────────────────────────────────

@retry(stop=stop_after_attempt(2), wait=wait_fixed(1))
async def geocode_address(address: str) -> dict | None:
    """
    Geocode an address string to coordinates.
    Tries Ola Maps first (better India coverage), falls back to Nominatim.
    """
    ola_key = get_settings().ola_maps_api_key or os.environ.get("OLA_MAPS_API_KEY", "")
    if ola_key:
        try:
            result = await _ola_geocode(ola_key, address)
            if result:
                return result
        except Exception as e:
            logger.warning("Ola geocoding failed, falling back to Nominatim", error=str(e))

    # Nominatim fallback
    async with httpx.AsyncClient(timeout=10) as client:
        try:
            resp = await client.get(
                f"{NOMINATIM_BASE}/search",
                params={"q": address, "format": "json", "limit": 1},
                headers=HEADERS,
            )
            data = resp.json()
            if data:
                return {"lat": float(data[0]["lat"]), "lng": float(data[0]["lon"])}
        except Exception as e:
            logger.warning("Nominatim geocoding failed", address=address, error=str(e))
    return None


async def _ola_geocode(api_key: str, address: str) -> dict | None:
    """Ola Maps forward geocoding."""
    async with httpx.AsyncClient(timeout=10) as client:
        resp = await client.get(
            "https://api.olamaps.io/places/v1/geocode",
            params={"address": address, "api_key": api_key},
        )
        if resp.status_code != 200:
            return None
        data = resp.json()
        results = data.get("geocodingResults") or data.get("results") or []
        if not results:
            return None
        loc = results[0].get("geometry", {}).get("location", {})
        lat = loc.get("lat")
        lng = loc.get("lng")
        if lat is not None and lng is not None:
            return {"lat": float(lat), "lng": float(lng)}
    return None


@retry(stop=stop_after_attempt(2), wait=wait_fixed(1))
async def reverse_geocode(lat: float, lng: float) -> str:
    """
    Reverse geocode coordinates to a human-readable address.
    Tries Ola Maps first (better India locality names), falls back to Nominatim.
    """
    ola_key = get_settings().ola_maps_api_key or os.environ.get("OLA_MAPS_API_KEY", "")
    if ola_key:
        try:
            label = await _ola_reverse_geocode(ola_key, lat, lng)
            if label:
                return label
        except Exception as e:
            logger.warning("Ola reverse geocode failed, falling back to Nominatim", error=str(e))

    # Nominatim fallback
    async with httpx.AsyncClient(timeout=10) as client:
        try:
            resp = await client.get(
                f"{NOMINATIM_BASE}/reverse",
                params={"lat": lat, "lon": lng, "format": "json"},
                headers=HEADERS,
            )
            data = resp.json()
            return data.get("display_name", f"{lat:.4f}, {lng:.4f}")
        except Exception as e:
            logger.warning("Nominatim reverse geocode failed", error=str(e))
    return f"{lat:.4f}, {lng:.4f}"


async def _ola_reverse_geocode(api_key: str, lat: float, lng: float) -> str | None:
    """Ola Maps reverse geocoding — returns a concise locality label."""
    async with httpx.AsyncClient(timeout=10) as client:
        resp = await client.get(
            "https://api.olamaps.io/places/v1/reverse-geocode",
            params={"latlng": f"{lat},{lng}", "api_key": api_key},
        )
        if resp.status_code != 200:
            return None
        data = resp.json()
        results = data.get("results") or []
        if not results:
            return None
        # Prefer a shorter, locality-level label over the full formatted address
        for r in results:
            types = r.get("types", [])
            if any(t in types for t in ("locality", "sublocality", "neighborhood")):
                return r.get("formatted_address") or r.get("name")
        return results[0].get("formatted_address") or results[0].get("name")


# ── Ola Maps Place Details ────────────────────────────────────────────────────

async def fetch_ola_place_details(place_id: str, api_key: str) -> dict | None:
    """
    Fetch enriched details for an Ola place_id.
    Returns phone, website, opening_hours, rating, photos, etc.
    The place_id comes from search/autocomplete results (stored as ola/<place_id>).
    """
    # Strip the "ola/" prefix we store internally
    raw_id = place_id.removeprefix("ola/")

    async with httpx.AsyncClient(timeout=10) as client:
        try:
            resp = await client.get(
                f"{OLA_MAPS_BASE}/details",
                params={"place_id": raw_id, "api_key": api_key},
            )
            if resp.status_code != 200:
                logger.warning("Ola place details non-200", place_id=raw_id, status=resp.status_code)
                return None
            data = resp.json()
            result = data.get("result") or data.get("place") or {}
            if not result:
                return None

            # Extract photo URLs — proxied through our backend to avoid CORS
            photos = []
            for photo in result.get("photos", [])[:5]:
                ref = photo.get("photo_reference")
                if ref:
                    photos.append(
                        f"/api/photos/proxy?photo_reference={ref}&maxwidth=800"
                    )

            # Parse opening hours into a consistent dict
            oh = result.get("opening_hours")
            opening_hours = None
            if oh:
                weekday_text = oh.get("weekday_text") or []
                opening_hours = {
                    "open_now": oh.get("open_now"),
                    "raw": ", ".join(weekday_text) if weekday_text else None,
                    "weekday_text": weekday_text,
                }

            return {
                "phone":         result.get("international_phone_number") or result.get("formatted_phone_number"),
                "website":       result.get("website"),
                "rating":        result.get("rating"),
                "rating_count":  result.get("user_ratings_total"),
                "opening_hours": opening_hours,
                "images":        photos,
                "address":       result.get("formatted_address"),
                "description":   result.get("editorial_summary", {}).get("overview") if result.get("editorial_summary") else None,
            }
        except Exception as e:
            logger.warning("Ola place details fetch failed", place_id=raw_id, error=str(e))
            return None


# ── Distance Matrix ───────────────────────────────────────────────────────────

async def ola_distance_matrix(
    origin_lat: float,
    origin_lng: float,
    places: list[dict],
    api_key: str,
) -> list[dict]:
    """
    Enrich a list of places with road distance + travel time from an origin
    using the Ola Maps Distance Matrix API.

    Each place dict must have 'lat' and 'lng'.
    Returns the same list with 'road_distance_km' and 'road_duration_min' added.
    """
    if not places:
        return places

    origins = f"{origin_lat},{origin_lng}"
    destinations = "|".join(f"{p['lat']},{p['lng']}" for p in places)

    async with httpx.AsyncClient(timeout=15) as client:
        try:
            resp = await client.get(
                "https://api.olamaps.io/routing/v1/distanceMatrix",
                params={
                    "origins":      origins,
                    "destinations": destinations,
                    "api_key":      api_key,
                },
            )
            if resp.status_code != 200:
                logger.warning("Distance matrix non-200", status=resp.status_code)
                return places

            data = resp.json()
            rows = data.get("rows", [])
            if not rows:
                return places

            elements = rows[0].get("elements", [])
            for i, element in enumerate(elements):
                if i >= len(places):
                    break
                if element.get("status") == "OK":
                    dist = element.get("distance", {})
                    dur  = element.get("duration", {})
                    places[i]["road_distance_km"] = round(
                        (dist.get("value", 0) if isinstance(dist, dict) else dist) / 1000, 2
                    )
                    places[i]["road_duration_min"] = round(
                        (dur.get("value", 0) if isinstance(dur, dict) else dur) / 60, 1
                    )

        except Exception as e:
            logger.warning("Distance matrix failed", error=str(e))

    return places


@retry(stop=stop_after_attempt(2), wait=wait_fixed(1))
async def fetch_place_by_osm_id(osm_id: str) -> dict | None:
    """Fetch a single place by its OSM ID string (e.g. 'node/8188054630')."""
    if not osm_id or osm_id.startswith("ola/") or osm_id.startswith("geo_") or osm_id.startswith("nominatim/"):
        logger.warning("Non-OSM place ID, skipping Overpass fetch", osm_id=osm_id)
        return None

    if "/" not in osm_id:
        return None

    try:
        osm_type, osm_num = osm_id.split("/", 1)
    except ValueError:
        logger.warning("Invalid OSM ID format", osm_id=osm_id)
        return None

    query = f"""
    [out:json][timeout:10];
    {osm_type}(id:{osm_num});
    out body;
    """
    try:
        async with httpx.AsyncClient(timeout=15, headers=HEADERS) as client:
            response = await client.post(
                "https://overpass-api.de/api/interpreter",
                data={"data": query},
            )
            response.raise_for_status()
            data = response.json()
            elements = data.get("elements", [])
            if not elements:
                return None
            el = elements[0]
            if not el.get("tags", {}).get("name"):
                return None
            return _parse_osm_element(el)
    except Exception as e:
        logger.warning("Overpass fetch failed", osm_id=osm_id, error=str(e))
        return None