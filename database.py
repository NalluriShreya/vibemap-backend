"""
MongoDB connection management using Motor (async driver).
Collections are exposed as module-level globals for easy import.
"""
from motor.motor_asyncio import AsyncIOMotorClient, AsyncIOMotorDatabase
from config import get_settings
import structlog

logger = structlog.get_logger()
settings = get_settings()

_client: AsyncIOMotorClient | None = None
_db: AsyncIOMotorDatabase | None = None


async def connect_db() -> None:
    global _client, _db
    _client = AsyncIOMotorClient(settings.mongodb_url)
    _db = _client[settings.db_name]
    await _create_indexes()
    logger.info("MongoDB connected", db=settings.db_name)


async def disconnect_db() -> None:
    global _client
    if _client:
        _client.close()
        logger.info("MongoDB disconnected")


def get_db() -> AsyncIOMotorDatabase:
    if _db is None:
        raise RuntimeError("Database not initialized. Call connect_db() first.")
    return _db


async def _drop_index_if_exists(collection, index_name: str) -> None:
    """Drop an index by name, ignoring errors if it doesn't exist."""
    try:
        await collection.drop_index(index_name)
    except Exception:
        pass


async def _create_indexes() -> None:
    """Create all required indexes on startup."""
    db = get_db()

    # Users
    await db.users.create_index("email", unique=True)

    # Places — drop any stale place_id index before recreating
    await _drop_index_if_exists(db.places, "place_id_1")
    await db.places.create_index("place_id", unique=True, sparse=True)
    await db.places.create_index([("name", "text"), ("tags", "text")])
    await db.places.create_index([("location", "2dsphere")])
    await db.places.create_index("place_type")

    # Vibe scores — delete legacy null-place_id docs, drop stale index, recreate
    await db.vibe_scores.delete_many({"place_id": None})
    await _drop_index_if_exists(db.vibe_scores, "place_id_1")
    await db.vibe_scores.create_index("place_id", unique=True, sparse=True)

    # Saved places — compound unique per user
    await db.saved_places.create_index([("user_id", 1), ("place_id", 1)], unique=True)

    # Search history — per user, sorted by recency
    await db.search_history.create_index([("user_id", 1), ("created_at", -1)])

    logger.info("MongoDB indexes created")