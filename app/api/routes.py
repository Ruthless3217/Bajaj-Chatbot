"""
FastAPI routes for the VoiceSalesUnderwritingAgent.

Endpoints:
  POST /api/v1/agent/run          — Auto-detect mode and dispatch
  POST /api/v1/agent/voice/audit  — Upload audio file (multipart)
  POST /api/v1/agent/chat         — Bilingual sales chat
  POST /api/v1/agent/underwrite   — Document underwriting
  GET  /api/v1/agent/health       — Health check
"""

import base64
import logging
from typing import Any, Dict, Optional

from fastapi import APIRouter, HTTPException, UploadFile, File, Form
from pydantic import BaseModel

from app.agents.voice_sales_underwriting_agent import VoiceSalesUnderwritingAgent
from app.schemas.agent_schemas import (
    AgentMode,
    CombinedAgentRequest,
    CombinedAgentResponse,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1/agent", tags=["Voice Sales & Underwriting Agent"])

# Singleton agent (re-used across requests)
_agent: Optional[VoiceSalesUnderwritingAgent] = None


def get_agent() -> VoiceSalesUnderwritingAgent:
    global _agent
    if _agent is None:
        _agent = VoiceSalesUnderwritingAgent()
    return _agent


# ──────────────────────────────────────────────────────────────────────────
# Schemas
# ──────────────────────────────────────────────────────────────────────────

class ChatRequest(BaseModel):
    message: str
    session_id: Optional[str] = None


class UnderwritingRequest(BaseModel):
    document_text: str
    filename: Optional[str] = "document"


# ──────────────────────────────────────────────────────────────────────────
# Routes
# ──────────────────────────────────────────────────────────────────────────

@router.get("/health")
async def health() -> Dict[str, str]:
    """Agent health check."""
    return {"status": "ok", "agent": "VoiceSalesUnderwritingAgent"}


@router.post("/run", response_model=CombinedAgentResponse)
async def run_agent(request: CombinedAgentRequest) -> Any:
    """
    Auto-detect mode and dispatch to the appropriate sub-agent.

    - Provide `audio_bytes_b64` → Voice Audit
    - Provide `customer_message` → Sales Chat
    - Provide `document_text`   → Underwriting
    - Or set `mode` explicitly.
    """
    try:
        result = await get_agent().run(request.model_dump(mode="json"))
        return result
    except Exception as exc:
        logger.error(f"/run failed: {exc}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(exc))


@router.post("/voice/audit")
async def voice_audit(
    file: UploadFile = File(..., description="Audio file (wav, mp3, ogg, …)"),
    call_id: Optional[str] = Form(None),
) -> Any:
    """
    Upload an audio file and receive a compliance audit report.

    Accepted MIME types: audio/wav, audio/mpeg, audio/ogg, audio/mp4, audio/aac
    """
    allowed_types = {"audio/wav", "audio/mpeg", "audio/ogg", "audio/mp4", "audio/aac",
                     "audio/x-wav", "audio/mp3"}
    if file.content_type and file.content_type not in allowed_types:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported media type '{file.content_type}'. "
                   f"Accepted: {', '.join(sorted(allowed_types))}",
        )
    try:
        audio_bytes = await file.read()
        mime = file.content_type or "audio/wav"
        result = await get_agent().audit_audio(audio_bytes, mime_type=mime, call_id=call_id)
        return {"status": "completed", "result": result}
    except Exception as exc:
        logger.error(f"/voice/audit failed: {exc}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(exc))


@router.post("/chat")
async def chat(request: ChatRequest) -> Any:
    """
    Bilingual (English / Hindi) insurance sales chat.

    Returns the agent response, detected customer profile, lead assessment,
    and product recommendations.
    """
    if not request.message.strip():
        raise HTTPException(status_code=422, detail="message must not be empty.")
    try:
        result = await get_agent().chat(request.message, session_id=request.session_id)
        return {"status": "completed", "result": result}
    except Exception as exc:
        logger.error(f"/chat failed: {exc}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(exc))


@router.post("/underwrite")
async def underwrite(request: UnderwritingRequest) -> Any:
    """
    Submit extracted proposal or application text for underwriting analysis.

    Returns a structured RiskAnalysis with verdict, confidence, risk factors,
    evidence citations, and any special conditions.
    """
    if not request.document_text.strip():
        raise HTTPException(status_code=422, detail="document_text must not be empty.")
    try:
        result = await get_agent().underwrite(
            request.document_text, filename=request.filename or "document"
        )
        return {"status": "completed", "result": result}
    except Exception as exc:
        logger.error(f"/underwrite failed: {exc}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(exc))
