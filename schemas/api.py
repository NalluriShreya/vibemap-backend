"""
Pydantic v2 schemas for API request and response shapes.
Separate from MongoDB documents to keep API contract stable.
"""
from pydantic import BaseModel, EmailStr, Field, field_validator
from typing import Optional, Any
from datetime import datetime


# ── Auth ──────────────────────────────────────────────────────────────────────

class SignupRequest(BaseModel):
    email: EmailStr
    password: str = Field(min_length=8)
    display_name: str = Field(min_length=2, max_length=50)


class LoginRequest(BaseModel):
    email: EmailStr
    password: str


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: "UserResponse"


class UserResponse(BaseModel):
    id: str
    email: str
    display_name: str
    avatar_url: Optional[str] = None
    preferences: dict = {}


# ── Search / AI intent ───────────────────────────────────────────────────────

class VibeIntent(BaseModel):
    """Structured output from Gemini intent extraction."""
    noise_level: str = "any"          # quiet / moderate / lively / loud / any
    lighting: str = "any"             # natural / warm / bright / dim / any
    crowd_density: str = "any"        # low / moderate / high / any
    purpose: str = ""                 # coding / reading / socializing / etc.
    ambience: list[str] = []          # ["calm", "focused", "creative"]
    place_types: list[str] = []       # ["cafe", "library", "park"]
    indoor_outdoor: str = "any"       # indoor / outdoor / any
    time_sensitivity: str = "any"     # morning / afternoon / evening / any
    weather_match: str = "any"        # rainy / sunny / any


class SearchRequest(BaseModel):
    query: str = Field(min_length=3, max_length=500)
    lat: float = Field(ge=-90, le=90)
    lng: float = Field(ge=-180, le=180)
    radius_km: float = Field(default=5.0, ge=0.5, le=50.0)
    limit: int = Field(default=10, ge=1, le=30)


# ── Place ─────────────────────────────────────────────────────────────────────

class GeoPointSchema(BaseModel):
    type: str = "Point"
    coordinates: list[float]  # [lng, lat]


class VibeScoreSchema(BaseModel):
    focus_score: float
    calmness_score: float
    social_score: float
    creativity_score: float
    introvert_score: float
    energy_score: float
    noise_level: str
    lighting: str
    crowd_density: str
    best_for: list[str]
    worst_for: list[str]
    ai_summary: Optional[str] = None


class PlaceCardResponse(BaseModel):
    """Lightweight place data for search results list."""
    id: str
    name: str
    place_type: str
    address: str
    lat: float
    lng: float
    tags: list[str]
    rating: Optional[float]
    vibe_scores: Optional[VibeScoreSchema] = None
    vibe_match_score: float = 0.0   # 0-100: how well it matches the query
    distance_km: Optional[float] = None
    duration_min: Optional[float] = None  # road travel time from Ola Distance Matrix
    thumbnail: Optional[str] = None


class PlaceDetailResponse(BaseModel):
    """Full place data for the detail page."""
    id: str
    name: str
    description: Optional[str]
    place_type: str
    address: str
    lat: float
    lng: float
    tags: list[str]
    rating: Optional[float]
    rating_count: int
    phone: Optional[str]
    website: Optional[str]
    images: list[str]
    amenities: list[str]
    opening_hours: Optional[dict]
    vibe_scores: Optional[VibeScoreSchema]
    is_saved: bool = False


class SearchResponse(BaseModel):
    query: str
    intent: VibeIntent
    places: list[PlaceCardResponse]
    total: int
    weather: Optional[dict] = None


# ── Route / Navigation ───────────────────────────────────────────────────────

class RouteRequest(BaseModel):
    origin_lat: float
    origin_lng: float
    dest_lat: float
    dest_lng: float
    profile: str = "foot-walking"  # foot-walking / cycling-regular / driving-car


class RouteStep(BaseModel):
    instruction: str
    distance_m: float
    duration_s: float


class RouteResponse(BaseModel):
    distance_km: float
    duration_min: float
    polyline: list[list[float]]  # list of [lat, lng] for Leaflet
    steps: list[RouteStep]
    profile: str


# ── Saved Places ─────────────────────────────────────────────────────────────

class SavePlaceRequest(BaseModel):
    place_id: str
    note: Optional[str] = None


class SavedPlaceResponse(BaseModel):
    id: str
    place_id: str
    note: Optional[str]
    visited: bool
    created_at: datetime
    place: Optional[PlaceCardResponse] = None


# ── Generic ───────────────────────────────────────────────────────────────────

class MessageResponse(BaseModel):
    message: str

class ErrorResponse(BaseModel):
    detail: str
    code: Optional[str] = None