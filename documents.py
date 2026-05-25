"""
MongoDB document models using Pydantic v2.
These represent the actual database documents.
"""
from pydantic import BaseModel, Field, field_validator
from typing import Optional, Any
from datetime import datetime
from bson import ObjectId


# ── ObjectId helper ──────────────────────────────────────────────────────────

class PyObjectId(str):
    @classmethod
    def __get_validators__(cls):
        yield cls.validate

    @classmethod
    def validate(cls, v):
        if not ObjectId.is_valid(str(v)):
            raise ValueError("Invalid ObjectId")
        return str(v)

    @classmethod
    def __get_pydantic_core_schema__(cls, source_type: Any, handler: Any):
        from pydantic_core import core_schema
        return core_schema.no_info_plain_validator_function(
            cls.validate,
            serialization=core_schema.to_string_ser_schema()
        )


# ── Base document ─────────────────────────────────────────────────────────────

class MongoBase(BaseModel):
    id: Optional[PyObjectId] = Field(default=None, alias="_id")
    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: datetime = Field(default_factory=datetime.utcnow)

    model_config = {"populate_by_name": True, "arbitrary_types_allowed": True}


# ── User ──────────────────────────────────────────────────────────────────────

class UserDocument(MongoBase):
    email: str
    hashed_password: str
    display_name: str
    avatar_url: Optional[str] = None
    preferences: dict = Field(default_factory=dict)
    is_active: bool = True


# ── Place ─────────────────────────────────────────────────────────────────────

class GeoPoint(BaseModel):
    type: str = "Point"
    coordinates: list[float]  # [longitude, latitude]


class PlaceDocument(MongoBase):
    name: str
    description: Optional[str] = None
    place_type: str  # cafe, library, park, workspace, restaurant, etc.
    address: str
    location: GeoPoint
    tags: list[str] = Field(default_factory=list)
    opening_hours: Optional[dict] = None  # e.g. {"mon": "08:00-22:00"}
    rating: Optional[float] = None
    rating_count: int = 0
    phone: Optional[str] = None
    website: Optional[str] = None
    images: list[str] = Field(default_factory=list)
    amenities: list[str] = Field(default_factory=list)
    # OSM / external source data
    osm_id: Optional[str] = None
    source: str = "nominatim"
    # Embedding vector (stored as list for MongoDB)
    embedding: Optional[list[float]] = None
    vibe_metadata: dict = Field(default_factory=dict)


# ── Vibe Scores ───────────────────────────────────────────────────────────────

class VibeScoreDocument(MongoBase):
    place_id: str
    focus_score: float = 0.0       # 0-100: good for focused work
    calmness_score: float = 0.0    # 0-100: peaceful, quiet
    social_score: float = 0.0      # 0-100: lively, good for groups
    creativity_score: float = 0.0  # 0-100: inspiring atmosphere
    introvert_score: float = 0.0   # 0-100: comfortable for introverts
    energy_score: float = 0.0      # 0-100: energetic vs restful
    noise_level: str = "moderate"  # quiet / moderate / lively / loud
    lighting: str = "mixed"        # natural / warm / bright / dim / mixed
    crowd_density: str = "moderate"
    best_for: list[str] = Field(default_factory=list)
    worst_for: list[str] = Field(default_factory=list)
    ai_summary: Optional[str] = None
    computed_at: datetime = Field(default_factory=datetime.utcnow)


# ── Saved Places ──────────────────────────────────────────────────────────────

class SavedPlaceDocument(MongoBase):
    user_id: str
    place_id: str
    note: Optional[str] = None
    visited: bool = False
    visited_at: Optional[datetime] = None


# ── Search History ────────────────────────────────────────────────────────────

class SearchHistoryDocument(MongoBase):
    user_id: str
    query: str
    intent: Optional[dict] = None   # parsed AI intent
    result_count: int = 0
    lat: Optional[float] = None
    lng: Optional[float] = None