"""
VibeMap FastAPI application entry point.
"""
import structlog
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from config import get_settings
from database import connect_db, disconnect_db
from routers.auth import router as auth_router
from routers.search import router as search_router
from routers.places import router as places_router, saved_router
from routers.routing import routing_router, weather_router
from routers.geocoding import geocoding_router
from routers.places import photo_router

settings = get_settings()
logger = structlog.get_logger()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup and shutdown lifecycle."""
    await connect_db()
    logger.info("VibeMap API started", env=settings.app_env)
    yield
    await disconnect_db()
    logger.info("VibeMap API stopped")


app = FastAPI(
    title="VibeMap API",
    description="AI-powered vibe-based place discovery",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Global error handler
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error("Unhandled exception", path=request.url.path, error=str(exc))
    return JSONResponse(status_code=500, content={"detail": "Internal server error"})


# Include all routers
app.include_router(auth_router)
app.include_router(search_router)
app.include_router(places_router)
app.include_router(saved_router)
app.include_router(routing_router)
app.include_router(weather_router)
app.include_router(geocoding_router)


@app.get("/health")
async def health():
    return {"status": "ok", "version": "1.0.0"}


@app.get("/")
async def root():
    return {"message": "VibeMap API — find places by vibe ✨"}

app.include_router(photo_router)