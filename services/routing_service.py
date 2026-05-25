"""
Routing — Ola Maps Directions API (primary) + ORS fallback.
Geocoding — Ola Maps (primary) + Nominatim fallback.
Weather — OpenWeatherMap (unchanged).
"""
import httpx
import structlog
from tenacity import retry, stop_after_attempt, wait_exponential
from config import get_settings
from schemas.api import RouteResponse, RouteStep

logger = structlog.get_logger()
settings = get_settings()

ORS_BASE = "https://api.openrouteservice.org"
OWM_BASE = "https://api.openweathermap.org/data/2.5"
OLA_DIRECTIONS_BASE = "https://api.olamaps.io/routing/v1"

# Ola profile mapping from ORS-style profiles
ORS_TO_OLA_MODE = {
    "foot-walking":    "walking",
    "cycling-regular": "cycling",
    "driving-car":     "driving",
}


# ── Routing ───────────────────────────────────────────────────────────────────

@retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=8))
async def get_route(
    origin_lat: float,
    origin_lng: float,
    dest_lat: float,
    dest_lng: float,
    profile: str = "foot-walking",
) -> RouteResponse:
    """
    Get a route between two points.
    Tries Ola Maps Directions API first (India-optimised, live traffic).
    Falls back to ORS if Ola fails or key is absent.
    """
    ola_key = getattr(settings, "ola_maps_api_key", "") or ""
    if ola_key:
        try:
            return await _ola_directions(ola_key, origin_lat, origin_lng, dest_lat, dest_lng, profile)
        except Exception as e:
            logger.warning("Ola Directions failed, falling back to ORS", error=str(e))

    return await _ors_directions(origin_lat, origin_lng, dest_lat, dest_lng, profile)


async def _ola_directions(
    api_key: str,
    origin_lat: float,
    origin_lng: float,
    dest_lat: float,
    dest_lng: float,
    profile: str,
) -> RouteResponse:
    """
    Ola Maps Directions API.
    Docs: https://maps.olakrutrim.com/docs/routing
    """
    mode = ORS_TO_OLA_MODE.get(profile, "driving")
    origin = f"{origin_lat},{origin_lng}"
    destination = f"{dest_lat},{dest_lng}"

    async with httpx.AsyncClient(timeout=15) as client:
        resp = await client.get(
            f"{OLA_DIRECTIONS_BASE}/directions",
            params={
                "origin":             origin,
                "destination":        destination,
                "mode":               mode,
                "steps":              "true",
                "overview":           "full",
                "language":           "en",
                "traffic_metadata":   "true",
                "api_key":            api_key,
            },
        )
        resp.raise_for_status()
        data = resp.json()

    routes = data.get("routes", [])
    if not routes:
        raise ValueError("Ola Directions returned no routes")

    route = routes[0]
    legs = route.get("legs", [])

    # Aggregate distance + duration across all legs
    total_dist_m = sum(leg.get("distance", 0) for leg in legs)
    total_dur_s  = sum(leg.get("duration", 0) for leg in legs)

    # Decode polyline from overview_polyline (encoded) or legs steps
    polyline: list[list[float]] = []
    overview = route.get("overview_polyline", {})
    if isinstance(overview, dict) and overview.get("points"):
        polyline = _decode_polyline(overview["points"])
    else:
        # Fall back to concatenating step polylines
        for leg in legs:
            for step in leg.get("steps", []):
                sp = step.get("polyline", {})
                if isinstance(sp, dict) and sp.get("points"):
                    polyline.extend(_decode_polyline(sp["points"]))

    # Parse turn-by-turn steps
    steps: list[RouteStep] = []
    for leg in legs:
        for step in leg.get("steps", []):
            html_instr = step.get("html_instructions", "") or step.get("instruction", "")
            # Strip simple HTML tags
            import re
            instruction = re.sub(r"<[^>]+>", " ", html_instr).strip()
            steps.append(RouteStep(
                instruction=instruction,
                distance_m=step.get("distance", {}).get("value", 0) if isinstance(step.get("distance"), dict) else step.get("distance", 0),
                duration_s=step.get("duration", {}).get("value", 0) if isinstance(step.get("duration"), dict) else step.get("duration", 0),
            ))

    return RouteResponse(
        distance_km=round(total_dist_m / 1000, 2),
        duration_min=round(total_dur_s / 60, 1),
        polyline=polyline,
        steps=steps,
        profile=profile,
    )


def _decode_polyline(encoded: str) -> list[list[float]]:
    """Google-style encoded polyline decoder → [[lat, lng], ...]"""
    coords: list[list[float]] = []
    index, lat, lng = 0, 0, 0
    while index < len(encoded):
        for is_lng in (False, True):
            shift, result = 0, 0
            while True:
                b = ord(encoded[index]) - 63
                index += 1
                result |= (b & 0x1F) << shift
                shift += 5
                if b < 0x20:
                    break
            delta = ~(result >> 1) if (result & 1) else (result >> 1)
            if is_lng:
                lng += delta
                coords.append([lat / 1e5, lng / 1e5])
            else:
                lat += delta
    return coords


@retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=8))
async def _ors_directions(
    origin_lat: float,
    origin_lng: float,
    dest_lat: float,
    dest_lng: float,
    profile: str,
) -> RouteResponse:
    """OpenRouteService fallback — unchanged from original."""
    url = f"{ORS_BASE}/v2/directions/{profile}/geojson"
    headers = {
        "Authorization": settings.ors_api_key,
        "Content-Type":  "application/json",
    }
    body = {
        "coordinates": [[origin_lng, origin_lat], [dest_lng, dest_lat]],
        "instructions": True,
        "language":     "en",
    }

    async with httpx.AsyncClient(timeout=15) as client:
        resp = await client.post(url, json=body, headers=headers)
        resp.raise_for_status()
        data = resp.json()

    feature = data["features"][0]
    props   = feature["properties"]
    summary = props["summary"]
    geometry = feature["geometry"]

    polyline = [[c[1], c[0]] for c in geometry["coordinates"]]

    steps: list[RouteStep] = []
    for seg in props.get("segments", []):
        for step in seg.get("steps", []):
            steps.append(RouteStep(
                instruction=step.get("instruction", ""),
                distance_m=step.get("distance", 0),
                duration_s=step.get("duration", 0),
            ))

    return RouteResponse(
        distance_km=round(summary["distance"] / 1000, 2),
        duration_min=round(summary["duration"] / 60, 1),
        polyline=polyline,
        steps=steps,
        profile=profile,
    )


# ── Weather ───────────────────────────────────────────────────────────────────

@retry(stop=stop_after_attempt(2), wait=wait_exponential(min=1, max=5))
async def get_weather(lat: float, lng: float) -> dict:
    async with httpx.AsyncClient(timeout=10) as client:
        try:
            resp = await client.get(
                f"{OWM_BASE}/weather",
                params={
                    "lat":   lat,
                    "lon":   lng,
                    "appid": settings.openweather_api_key,
                    "units": "metric",
                },
            )
            resp.raise_for_status()
            data = resp.json()
            weather = data["weather"][0]
            main    = data["main"]
            wind    = data.get("wind", {})
            return {
                "condition":    weather["main"],
                "description":  weather["description"],
                "icon":         weather["icon"],
                "icon_url":     f"https://openweathermap.org/img/wn/{weather['icon']}@2x.png",
                "temp_c":       round(main["temp"]),
                "feels_like_c": round(main["feels_like"]),
                "humidity":     main["humidity"],
                "wind_kph":     round(wind.get("speed", 0) * 3.6),
                "is_raining":   weather["main"].lower() in ("rain", "drizzle", "thunderstorm"),
                "is_sunny":     weather["main"].lower() in ("clear",),
                "is_cold":      main["temp"] < 15,
                "is_hot":       main["temp"] > 30,
            }
        except Exception as e:
            logger.warning("Weather fetch failed", error=str(e))
            return _default_weather()


def _default_weather() -> dict:
    return {
        "condition": "Unknown", "description": "Weather data unavailable",
        "icon": "01d", "icon_url": "",
        "temp_c": 22, "feels_like_c": 22, "humidity": 50, "wind_kph": 0,
        "is_raining": False, "is_sunny": True, "is_cold": False, "is_hot": False,
    }


def weather_boosts_indoor(weather: dict) -> bool:
    return weather.get("is_raining") or weather.get("is_cold") or weather.get("is_hot")


def weather_boosts_outdoor(weather: dict) -> bool:
    return weather.get("is_sunny") and not weather.get("is_cold") and not weather.get("is_hot")
