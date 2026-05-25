"""
Routing and weather routers.
"""
from fastapi import APIRouter, HTTPException
from schemas.api import RouteRequest, RouteResponse
from services.routing_service import get_route, get_weather

routing_router = APIRouter(prefix="/api/route", tags=["routing"])
weather_router = APIRouter(prefix="/api/weather", tags=["weather"])


@routing_router.post("", response_model=RouteResponse)
async def calculate_route(req: RouteRequest):
    """
    Calculate a route between two points.
    Returns polyline, distance, duration, and turn-by-turn steps.
    """
    try:
        return await get_route(
            req.origin_lat, req.origin_lng,
            req.dest_lat, req.dest_lng,
            req.profile,
        )
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Routing service error: {str(e)}")


@weather_router.get("")
async def fetch_weather(lat: float, lng: float):
    """Get current weather at a coordinate."""
    return await get_weather(lat, lng)