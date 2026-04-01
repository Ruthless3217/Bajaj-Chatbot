"""
Application configuration loaded from environment variables.
"""
import os
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # ── Gemini / LLM ──────────────────────────────────────────────────────
    GEMINI_API_KEY: str = os.environ.get("GEMINI_API_KEY", "")

    # ── LangSmith tracing (optional) ──────────────────────────────────────
    LANGCHAIN_API_KEY: str = os.environ.get("LANGCHAIN_API_KEY", "")
    LANGCHAIN_TRACING_V2: str = os.environ.get("LANGCHAIN_TRACING_V2", "false")
    LANGCHAIN_PROJECT: str = os.environ.get("LANGCHAIN_PROJECT", "voice-sales-underwriting-agent")

    # ── Server ─────────────────────────────────────────────────────────────
    APP_HOST: str = "0.0.0.0"
    APP_PORT: int = 8000
    APP_RELOAD: bool = True
    LOG_LEVEL: str = "info"

    # ── CORS ───────────────────────────────────────────────────────────────
    CORS_ORIGINS: list = ["*"]

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        extra = "ignore"


settings = Settings()
