"""
Application configuration using pydantic-settings.
Environment variables are loaded from .env file automatically.
"""
from pydantic_settings import BaseSettings
from functools import lru_cache


class Settings(BaseSettings):
    # App
    app_env: str = "development"
    log_level: str = "INFO"

    # MongoDB
    mongodb_url: str
    db_name: str = "vibemap"

    # Auth
    jwt_secret: str
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = 60 * 24 * 7  # 7 days

    # APIs
    gemini_api_key: str
    ors_api_key: str
    openweather_api_key: str
    geoapify_api_key: str = ""   # legacy, kept for backward compat
    ola_maps_api_key: str = ""   # free at https://maps.olakrutrim.com 2014 500k calls/month

    # CORS
    cors_origins: str = "http://localhost:5173"

    @property
    def cors_origins_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",")]

    class Config:
        env_file = ".env"
        case_sensitive = False


@lru_cache()
def get_settings() -> Settings:
    return Settings()