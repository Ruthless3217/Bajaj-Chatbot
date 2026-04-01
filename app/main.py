"""
FastAPI application entry point for the Voice + Sales & Underwriting Agent.
"""
import logging
import os

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router
from app.config import settings

# ── Logging ────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=getattr(logging, settings.LOG_LEVEL.upper(), logging.INFO),
    format="%(asctime)s [%(levelname)s] %(name)s – %(message)s",
)
logger = logging.getLogger(__name__)

# ── LangSmith tracing (optional) ──────────────────────────────────────────
if settings.LANGCHAIN_API_KEY:
    os.environ.setdefault("LANGCHAIN_API_KEY",       settings.LANGCHAIN_API_KEY)
    os.environ.setdefault("LANGCHAIN_TRACING_V2",    settings.LANGCHAIN_TRACING_V2)
    os.environ.setdefault("LANGCHAIN_PROJECT",       settings.LANGCHAIN_PROJECT)
    logger.info(f"LangSmith tracing enabled – project: {settings.LANGCHAIN_PROJECT}")

# ── FastAPI app ─────────────────────────────────────────────────────────────
app = FastAPI(
    title="Voice + Sales & Underwriting Agent",
    description=(
        "A unified AI agent combining:\n"
        "- **Voice Audit Agent** – call transcription & IRDAI violation detection\n"
        "- **Sales & Underwriting Agent** – bilingual chat, lead scoring & document risk analysis\n\n"
        "Built with LangGraph · Google Gemini · Pydantic v2 · FastAPI"
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# ── CORS ────────────────────────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Routes ──────────────────────────────────────────────────────────────────
app.include_router(router)


@app.get("/", tags=["Root"])
async def root():
    return {
        "name": "Voice + Sales & Underwriting Agent",
        "version": "1.0.0",
        "docs": "/docs",
        "endpoints": {
            "auto_dispatch":    "POST /api/v1/agent/run",
            "voice_audit":      "POST /api/v1/agent/voice/audit",
            "chat":             "POST /api/v1/agent/chat",
            "underwriting":     "POST /api/v1/agent/underwrite",
            "health":           "GET  /api/v1/agent/health",
        },
    }


# ── Dev server ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app.main:app",
        host=settings.APP_HOST,
        port=settings.APP_PORT,
        reload=settings.APP_RELOAD,
        log_level=settings.LOG_LEVEL,
    )
