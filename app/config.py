"""Application configuration loaded from environment variables."""

import os
from functools import lru_cache

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings for the ResuMatch POC service."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "ResuMatch Agent POC"
    app_version: str = "0.1.0"
    gemini_api_key: str | None = Field(default=None, description="Google Gemini API key.")
    gemini_model: str = Field(default="gemini-4-hydrogen", description="Gemini model ID.")
    gemini_temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    max_tool_calls: int = Field(default=8, ge=1, le=20)

    @model_validator(mode="after")
    def _normalize_api_key(self) -> "Settings":
        # Allow GOOGLE_API_KEY as fallback if GEMINI_API_KEY is unset or blank.
        raw_key = (self.gemini_api_key or "").strip()
        if not raw_key:
            raw_key = os.getenv("GOOGLE_API_KEY", "").strip()
        self.gemini_api_key = raw_key or None
        return self


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()

