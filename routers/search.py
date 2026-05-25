"""
Search router — AI-powered natural language place search.
"""
from fastapi import APIRouter, Depends
from schemas.api import SearchRequest, SearchResponse
from services.place_service import search_places
from middleware.auth import get_optional_user

router = APIRouter(prefix="/api/search", tags=["search"])


@router.post("", response_model=SearchResponse)
async def search(req: SearchRequest, current_user: dict | None = Depends(get_optional_user)):
    """
    Main AI search endpoint.
    Accepts natural language query + coordinates.
    Returns ranked places with vibe scores.
    """
    user_id = current_user["sub"] if current_user else None
    return await search_places(req, user_id=user_id)