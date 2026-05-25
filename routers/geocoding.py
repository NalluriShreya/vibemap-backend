"""
Geocoding router — exposes Ola Maps geocoding to the frontend.
"""
from fastapi import APIRouter, HTTPException, Query
from services.geocoding_service import geocode_address, reverse_geocode

geocoding_router = APIRouter(prefix="/api/geocode", tags=["geocoding"])


@geocoding_router.get("/forward")
async def forward_geocode(address: str = Query(..., min_length=2, max_length=200)):
    """
    Forward geocode: address string → {lat, lng}.
    Uses Ola Maps (India-optimised) with Nominatim fallback.
    """
    result = await geocode_address(address)
    if not result:
        raise HTTPException(status_code=404, detail="Location not found")
    return result


@geocoding_router.get("/reverse")
async def reverse_geocode_endpoint(
    lat: float = Query(..., ge=-90, le=90),
    lng: float = Query(..., ge=-180, le=180),
):
    """
    Reverse geocode: {lat, lng} → human-readable address label.
    Uses Ola Maps (better India locality names) with Nominatim fallback.
    """
    label = await reverse_geocode(lat, lng)
    return {"label": label}
