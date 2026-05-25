"""
Search history router — lets authenticated users retrieve their past queries.
"""
from fastapi import APIRouter, Depends
from bson import ObjectId
from database import get_db
from middleware.auth import get_current_user

router = APIRouter(prefix="/api/history", tags=["history"])


@router.get("")
async def get_history(current_user: dict = Depends(get_current_user)):
    db = get_db()
    cursor = db.search_history.find(
        {"user_id": current_user["sub"]}
    ).sort("created_at", -1).limit(20)
    docs = await cursor.to_list(length=20)
    return [
        {
            "id": str(d["_id"]),
            "query": d["query"],
            "result_count": d.get("result_count", 0),
            "created_at": d.get("created_at"),
        }
        for d in docs
    ]