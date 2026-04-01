"""
Voice + Sales & Underwriting Agent  (Combined)
===============================================
A single, self-contained LangGraph-based agent that merges the capabilities of:

  1.  Voice Audit Agent
      • Ingests audio files via Google Gemini (audio/inline_data)
      • Transcribes, analyses sentiment, extracts entities
      • Detects IRDAI/compliance violations (pressure tactics, misleading claims …)
      • Returns structured VoiceAnalysisResult

  2.  Sales & Underwriting Agent
      • Bilingual (English / Hindi) customer-facing chat
      • RAG-style context retrieval and guardrail filtering
      • Customer profile extraction + lead qualification scoring
      • Document-level underwriting risk analysis via Gemini

Architecture
------------
  Input ──► detect_mode() ──► [voice | chat | underwriting] ──► combined_output

LangGraph Nodes
---------------
  detect_mode          → Inspect input, decide which sub-pipeline to run
  transcribe_audio     → (Voice) Send audio bytes to Gemini, get JSON transcript
  analyse_voice        → (Voice) Parse Gemini response into VoiceAnalysisResult
  run_chat             → (Chat) Bilingual response + profile extraction
  assess_lead          → (Chat) Lead scoring based on extracted profile
  run_underwriting     → (Underwriting) Document risk analysis via Gemini
  aggregate_output     → Merge all sub-results into CombinedAgentResponse

Stack: LangGraph · Pydantic v2 · google-generativeai · asyncio
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import re
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

from pydantic import BaseModel

# ── LangGraph ──────────────────────────────────────────────────────────────
try:
    from langgraph.graph import StateGraph, END
    LANGGRAPH_AVAILABLE = True
except ImportError:
    LANGGRAPH_AVAILABLE = False

# ── Google Gemini ──────────────────────────────────────────────────────────
try:
    import google.generativeai as genai
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False
    genai = None  # type: ignore

# ── Local schemas ──────────────────────────────────────────────────────────
from app.schemas.agent_schemas import (
    AgentMode,
    BusinessInsight,
    CallViolation,
    ChatMessage,
    CombinedAgentResponse,
    CustomerProfile,
    EvidenceItem,
    Language,
    LeadAssessment,
    LeadCategory,
    RiskAnalysis,
    RiskFactor,
    SalesAgentResponse,
    SentimentScore,
    ServiceRecommendation,
    VoiceAnalysisResult,
)

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════
# LangGraph state  (single dict that travels through all nodes)
# ═══════════════════════════════════════════════════════════════════════════

class AgentState(BaseModel):
    """Mutable state object shared across all LangGraph nodes."""
    # ── Routing ────────────────────────────────────────────────────────────
    mode: Optional[AgentMode] = None

    # ── Voice inputs ───────────────────────────────────────────────────────
    audio_bytes_b64: Optional[str] = None
    mime_type: str = "audio/wav"
    call_id: str = ""
    raw_transcript: List[Dict[str, Any]] = []

    # ── Chat inputs ────────────────────────────────────────────────────────
    session_id: str = ""
    customer_message: str = ""

    # ── Underwriting inputs ────────────────────────────────────────────────
    document_text: Optional[str] = None
    document_filename: Optional[str] = None

    # ── Intermediate / output ──────────────────────────────────────────────
    voice_result: Optional[Dict[str, Any]] = None
    sales_result: Optional[Dict[str, Any]] = None
    underwriting_result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    status: str = "pending"

    class Config:
        arbitrary_types_allowed = True


# ═══════════════════════════════════════════════════════════════════════════
# VoiceSalesUnderwritingAgent
# ═══════════════════════════════════════════════════════════════════════════

class VoiceSalesUnderwritingAgent:
    """
    Combined Voice Audit + Sales & Underwriting Agent.

    Usage:
        agent = VoiceSalesUnderwritingAgent()

        # Audio audit
        result = await agent.run({
            "audio_bytes_b64": "<base64>",
            "mime_type": "audio/wav",
            "call_id": "CALL-001"
        })

        # Bilingual chat
        result = await agent.run({
            "customer_message": "Namaste, mujhe insurance chahiye",
            "session_id": "SES-001"
        })

        # Underwriting
        result = await agent.run({
            "document_text": "<Full proposal text …>",
            "document_filename": "proposal.pdf"
        })
    """

    # ── Pressure-tactic phrases (Voice) ────────────────────────────────────
    PRESSURE_TACTICS_PHRASES: List[str] = [
        "offer expires today", "last chance", "only today",
        "limited time offer", "act now", "don't miss",
        "aaj ka aakhri mauka", "abhi le lo", "kal band ho jayega",
    ]

    # ── Prohibited sales claims (Chat guardrails) ──────────────────────────
    PROHIBITED_CLAIMS: List[str] = [
        "guaranteed success", "no risk", "100% assured",
        "double your investment", "absolute certainty",
        "guaranteed returns", "pura paisa wapas",
    ]

    # ── Hindi lexical patterns for language detection ──────────────────────
    HINDI_PATTERNS: List[str] = [
        "namaste", "namaskar", "kaise", "kya", "mujhe", "chahiye",
        "batao", "bataiye", "kitna", "kitni", "kab", "kyun", "aur", "nahi",
        "haan", "theek", "paisa", "bima", "policy", "insurance chahiye",
    ]

    # ── Occupation lead-quality weights ────────────────────────────────────
    OCCUPATION_WEIGHT: Dict[str, float] = {
        "office": 1.0, "it": 1.2, "teacher": 1.1, "driver": 0.8,
        "construction": 0.7, "mining": 0.6, "pilot": 1.5, "military": 1.3,
        "doctor": 1.4, "engineer": 1.3, "business": 1.2, "self": 1.1,
    }

    # ── Gemini underwriting system prompt ──────────────────────────────────
    UNDERWRITING_SYSTEM_PROMPT: str = (
        "You are an expert insurance underwriter at Bajaj Life Insurance. "
        "Analyse the provided proposal document and output a structured risk "
        "assessment strictly as valid JSON. Be precise, cite evidence, and "
        "provide actionable recommendations."
    )

    def __init__(self) -> None:
        self._gemini_model: Optional[Any] = None
        self._conversation_history: Dict[str, List[ChatMessage]] = {}
        self._customer_profiles: Dict[str, CustomerProfile] = {}
        self._graph: Optional[Any] = None

        self._init_gemini()
        self._build_graph()
        logger.info("VoiceSalesUnderwritingAgent initialised ✓")

    # ───────────────────────────────────────────────────────────────────────
    # Initialisation helpers
    # ───────────────────────────────────────────────────────────────────────

    def _init_gemini(self) -> None:
        """Configure the Gemini client from GEMINI_API_KEY env var."""
        if not GEMINI_AVAILABLE:
            logger.warning("google-generativeai not installed; Gemini features disabled.")
            return
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            logger.warning("GEMINI_API_KEY not set; Gemini features disabled.")
            return
        try:
            genai.configure(api_key=api_key)
            self._gemini_model = genai.GenerativeModel("gemini-2.0-flash")
            logger.info("Gemini model (gemini-2.0-flash) ready ✓")
        except Exception as exc:
            logger.error(f"Gemini init failed: {exc}")

    def _build_graph(self) -> None:
        """Compile the LangGraph state-machine."""
        if not LANGGRAPH_AVAILABLE:
            logger.warning("langgraph not installed; running in linear fallback mode.")
            return

        builder = StateGraph(dict)

        # Nodes
        builder.add_node("detect_mode", self._node_detect_mode)
        builder.add_node("transcribe_audio", self._node_transcribe_audio)
        builder.add_node("analyse_voice", self._node_analyse_voice)
        builder.add_node("run_chat", self._node_run_chat)
        builder.add_node("assess_lead", self._node_assess_lead)
        builder.add_node("run_underwriting", self._node_run_underwriting)
        builder.add_node("aggregate_output", self._node_aggregate_output)

        # Entry → routing
        builder.set_entry_point("detect_mode")

        # Conditional edges from detect_mode
        builder.add_conditional_edges(
            "detect_mode",
            lambda s: s.get("mode", "chat"),
            {
                AgentMode.VOICE: "transcribe_audio",
                AgentMode.CHAT: "run_chat",
                AgentMode.UNDERWRITING: "run_underwriting",
            },
        )

        # Voice pipeline
        builder.add_edge("transcribe_audio", "analyse_voice")
        builder.add_edge("analyse_voice", "aggregate_output")

        # Chat pipeline
        builder.add_edge("run_chat", "assess_lead")
        builder.add_edge("assess_lead", "aggregate_output")

        # Underwriting pipeline
        builder.add_edge("run_underwriting", "aggregate_output")

        # Terminal
        builder.add_edge("aggregate_output", END)

        self._graph = builder.compile()
        logger.info("LangGraph compiled ✓")

    # ───────────────────────────────────────────────────────────────────────
    # Public entry point
    # ───────────────────────────────────────────────────────────────────────

    async def run(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Main entry point.  Accepts a raw dict matching CombinedAgentRequest.
        Returns a dict matching CombinedAgentResponse.
        """
        state: Dict[str, Any] = {
            "mode": input_data.get("mode"),
            "audio_bytes_b64": input_data.get("audio_bytes_b64"),
            "mime_type": input_data.get("mime_type", "audio/wav"),
            "call_id": input_data.get("call_id", f"call_{datetime.now().timestamp()}"),
            "raw_transcript": input_data.get("transcript", []),
            "session_id": input_data.get("session_id", f"ses_{uuid.uuid4().hex[:8]}"),
            "customer_message": input_data.get("customer_message", ""),
            "document_text": input_data.get("document_text"),
            "document_filename": input_data.get("document_filename", "document"),
            "voice_result": None,
            "sales_result": None,
            "underwriting_result": None,
            "error": None,
            "status": "pending",
        }

        if self._graph:
            final_state = await self._graph.ainvoke(state)
        else:
            # Linear fallback when LangGraph is not installed
            final_state = await self._linear_run(state)

        return CombinedAgentResponse(
            mode=final_state.get("mode"),
            status=final_state.get("status", "completed"),
            error=final_state.get("error"),
            voice_result=final_state.get("voice_result"),
            sales_result=final_state.get("sales_result"),
            underwriting_result=final_state.get("underwriting_result"),
        ).model_dump(mode="json")

    async def _linear_run(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """Fallback sequential execution without LangGraph."""
        state = await self._node_detect_mode(state)
        mode = state.get("mode")
        if mode == AgentMode.VOICE:
            state = await self._node_transcribe_audio(state)
            state = await self._node_analyse_voice(state)
        elif mode == AgentMode.CHAT:
            state = await self._node_run_chat(state)
            state = await self._node_assess_lead(state)
        elif mode == AgentMode.UNDERWRITING:
            state = await self._node_run_underwriting(state)
        return await self._node_aggregate_output(state)

    # ═══════════════════════════════════════════════════════════════════════
    # LangGraph Nodes
    # ═══════════════════════════════════════════════════════════════════════

    async def _node_detect_mode(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """Node 1: Auto-detect which sub-agent to activate."""
        if state.get("mode"):  # explicit override
            return state

        if state.get("audio_bytes_b64") or state.get("raw_transcript"):
            state["mode"] = AgentMode.VOICE
        elif state.get("customer_message"):
            state["mode"] = AgentMode.CHAT
        elif state.get("document_text"):
            state["mode"] = AgentMode.UNDERWRITING
        else:
            state["mode"] = AgentMode.CHAT   # safe default

        logger.info(f"Auto-detected mode: {state['mode']}")
        return state

    # ── Voice Nodes ─────────────────────────────────────────────────────────

    async def _node_transcribe_audio(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """Node 2a (Voice): Send audio to Gemini; receive JSON compliance report."""
        audio_b64 = state.get("audio_bytes_b64")
        mime_type = state.get("mime_type", "audio/wav")
        call_id = state.get("call_id", "unknown")

        if not audio_b64:
            # Use pre-provided transcript or placeholder
            state["raw_transcript"] = state.get("raw_transcript") or [
                {"timestamp": 0,  "speaker": "agent",    "text": "Hello, how can I help you today?"},
                {"timestamp": 5,  "speaker": "customer", "text": "I need information about insurance plans."},
                {"timestamp": 15, "speaker": "agent",    "text": "We have excellent plans — offer expires today, so decide quickly!"},
            ]
            logger.info("No audio bytes provided; using placeholder transcript.")
            return state

        if not self._gemini_model:
            logger.warning("Gemini unavailable; cannot transcribe audio.")
            state["voice_result"] = {
                "call_id": call_id,
                "error": "Gemini model not configured.",
                "status": "failed",
            }
            return state

        prompt = """\
You are a compliance evaluation agent.
Listen to this call and identify potential compliance or regulatory violations
based on standard ethical and professional guidelines. Provide a structured audit report.

Focus on:
1. Misleading or false claims
2. Omission of critical disclosures or risks
3. Failure to provide mandatory information (e.g. IRDAI disclosures)
4. High-pressure sales tactics or unethical behavior
5. General professionalism and script adherence

Provide your response ONLY as a JSON object with this exact structure:
{
    "riskScore": <0-100>,
    "riskLevel": "Low" | "Medium" | "High",
    "summary": "<brief summary>",
    "metadata": {
        "agentName": "<string or Unknown>",
        "customerName": "<string or Unknown>",
        "duration": "<mm:ss>",
        "department": "<string or Unknown>",
        "callDate": "<string or Unknown>"
    },
    "issues": [
        {
            "id": "<unique_id>",
            "category": "<violation type>",
            "excerpt": "<exact quote from call>",
            "explanation": "<why this is a violation>",
            "confidence": <0.0-1.0>,
            "startTime": <seconds>,
            "endTime": <seconds>,
            "severity": "critical" | "major" | "minor"
        }
    ],
    "transcript": [
        {
            "speaker": "Agent" | "Customer",
            "text": "<dialogue>",
            "timestamp": "<mm:ss>"
        }
    ]
}"""

        try:
            raw_text = await self._call_gemini_audio(audio_b64, mime_type, prompt)
            state["_gemini_voice_raw"] = raw_text
        except Exception as exc:
            logger.error(f"Gemini audio call failed: {exc}")
            state["voice_result"] = {"call_id": call_id, "error": str(exc), "status": "failed"}

        return state

    async def _node_analyse_voice(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """Node 2b (Voice): Parse Gemini output into VoiceAnalysisResult."""
        call_id = state.get("call_id", "unknown")

        # If voice_result is already set (error path), skip
        if state.get("voice_result"):
            return state

        raw = state.get("_gemini_voice_raw")
        if raw:
            result_dict = self._parse_gemini_voice_response(raw, call_id)
        else:
            # Build from pre-provided or placeholder transcript
            transcript = state.get("raw_transcript", [])
            violations = await self._detect_violations_from_transcript(transcript)
            sentiment = await self._analyse_sentiment(transcript)
            entities = self._extract_entities_sync(" ".join(t.get("text", "") for t in transcript))
            insights = await self._generate_business_insights(transcript, violations)
            timestamps = [t.get("timestamp", 0) for t in transcript]
            duration = max(timestamps) - min(timestamps) if timestamps else 0.0

            result = VoiceAnalysisResult(
                call_id=call_id,
                duration_seconds=duration,
                speakers=list({t.get("speaker", "unknown") for t in transcript}),
                transcript=transcript,
                sentiment_analysis=sentiment,
                extracted_entities=entities,
                violations=violations,
                business_insights=insights,
                status="completed",
            )
            result_dict = result.model_dump(mode="json")

        state["voice_result"] = result_dict
        return state

    # ── Chat / Sales Nodes ──────────────────────────────────────────────────

    async def _node_run_chat(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """Node 3a (Chat): Detect language → RAG → generate response → guardrails."""
        message = state.get("customer_message", "")
        session_id = state.get("session_id", f"ses_{uuid.uuid4().hex[:8]}")

        language = self._detect_language(message)
        user_msg = ChatMessage(
            role="user", content=message,
            timestamp=datetime.now(), language=language,
        )
        self._add_to_history(session_id, user_msg)

        context = await self._retrieve_context(message)
        response_text = await self._generate_chat_response(message, context, language)
        filtered = await self._apply_guardrails(response_text)

        assistant_msg = ChatMessage(
            role="assistant", content=filtered,
            timestamp=datetime.now(), language=language,
        )
        self._add_to_history(session_id, assistant_msg)

        profile = await self._extract_profile(session_id)

        state["_chat_session_id"] = session_id
        state["_chat_language"] = language
        state["_chat_profile"] = profile
        state["_chat_filtered_response"] = filtered
        return state

    async def _node_assess_lead(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """Node 3b (Chat): Lead quality scoring + recommendations."""
        session_id = state.get("_chat_session_id", state.get("session_id", ""))
        language = state.get("_chat_language", Language.ENGLISH)
        profile: CustomerProfile = state.get("_chat_profile", CustomerProfile())
        filtered_response = state.get("_chat_filtered_response", "")

        lead_quality: Optional[LeadAssessment] = None
        if self._has_minimum_profile(profile):
            lead_quality = await self._assess_lead(profile)

        recommendations = await self._get_recommendations(profile, state.get("customer_message", ""))

        sales_response = SalesAgentResponse(
            session_id=session_id,
            language=language,
            messages=self._conversation_history.get(session_id, [])[-10:],
            extracted_profile=profile,
            lead_assessment=lead_quality,
            service_recommendations=recommendations,
            compliance_flags=[],
        )
        state["sales_result"] = sales_response.model_dump(mode="json")
        return state

    # ── Underwriting Nodes ──────────────────────────────────────────────────

    async def _node_run_underwriting(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """Node 4 (Underwriting): Analyse proposal document via Gemini."""
        doc_text = state.get("document_text", "")
        doc_name = state.get("document_filename", "document")

        if not doc_text:
            state["underwriting_result"] = {
                "error": "No document text provided for underwriting.",
                "status": "failed",
            }
            return state

        result = await self._analyse_document(doc_text, doc_name)
        state["underwriting_result"] = result.model_dump(mode="json") if result else {
            "error": "Underwriting analysis returned no result.",
            "status": "failed",
        }
        return state

    # ── Aggregation Node ────────────────────────────────────────────────────

    async def _node_aggregate_output(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """Final node: mark status and clean up ephemeral keys."""
        state["status"] = (
            "failed"
            if state.get("error") or state.get("voice_result", {}).get("status") == "failed"
            else "completed"
        )
        # Remove internal scratch keys
        for key in ["_gemini_voice_raw", "_chat_session_id", "_chat_language",
                    "_chat_profile", "_chat_filtered_response"]:
            state.pop(key, None)
        logger.info(f"Agent completed with status: {state['status']}")
        return state

    # ═══════════════════════════════════════════════════════════════════════
    # Voice helpers
    # ═══════════════════════════════════════════════════════════════════════

    async def _call_gemini_audio(
        self, audio_b64: str, mime_type: str, prompt: str
    ) -> str:
        """Async wrapper for the blocking Gemini audio call."""
        def _blocking() -> str:
            audio_part = {"inline_data": {"data": audio_b64, "mime_type": mime_type}}
            resp = self._gemini_model.generate_content(
                [audio_part, prompt],
                generation_config={"response_mime_type": "application/json"},
            )
            return resp.text

        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, _blocking)

    def _parse_gemini_voice_response(
        self, response_text: str, call_id: str
    ) -> Dict[str, Any]:
        """Parse the raw Gemini JSON text into a VoiceAnalysisResult dict."""
        cleaned = response_text.strip()
        # Strip markdown fences
        if cleaned.startswith("```json"):
            cleaned = cleaned[7:]
        elif cleaned.startswith("```"):
            cleaned = cleaned[3:]
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3]
        cleaned = cleaned.strip()
        # Fix trailing commas
        cleaned = re.sub(r",\s*([}\]])", r"\1", cleaned)

        try:
            data = json.loads(cleaned)
        except json.JSONDecodeError as exc:
            logger.error(f"Failed to parse Gemini voice response: {exc}")
            m = re.search(r"\{[\s\S]*\}", response_text)
            if m:
                try:
                    data = json.loads(re.sub(r",\s*([}\]])", r"\1", m.group(0)))
                except json.JSONDecodeError:
                    return {"call_id": call_id, "error": str(exc), "status": "failed", "raw": response_text[:500]}
            else:
                return {"call_id": call_id, "error": str(exc), "status": "failed"}

        # Map transcript
        transcript: List[Dict[str, Any]] = []
        for item in data.get("transcript", []):
            transcript.append({
                "speaker": item.get("speaker", "Unknown").lower(),
                "text": item.get("text", ""),
                "timestamp": self._parse_timestamp(item.get("timestamp", "00:00")),
            })

        # Map violations
        violations: List[CallViolation] = []
        for issue in data.get("issues", []):
            violations.append(CallViolation(
                type=issue.get("category", "unknown"),
                severity=issue.get("severity", "minor"),
                timestamp=float(issue.get("startTime", 0)),
                evidence=issue.get("excerpt", ""),
                suggested_correction=issue.get("explanation", ""),
            ))

        sentiment: Dict[str, SentimentScore] = {
            "agent": SentimentScore(overall=0.5, trajectory=[0.5]),
            "customer": SentimentScore(overall=0.5, trajectory=[0.5]),
        }

        full_text = " ".join(t.get("text", "") for t in transcript)
        entities = self._extract_entities_sync(full_text)
        metadata = data.get("metadata", {})

        insights = BusinessInsight(
            call_reason="inquiry",
            resolution="pending",
            cross_sell_attempts=[],
            recommended_followup="Review flagged violations" if violations else None,
        )

        duration = self._parse_timestamp(metadata.get("duration", "00:00"))

        result = VoiceAnalysisResult(
            call_id=call_id,
            duration_seconds=duration,
            speakers=["agent", "customer"],
            transcript=transcript,
            sentiment_analysis=sentiment,
            extracted_entities=entities,
            violations=violations,
            business_insights=insights,
            gemini_risk_score=data.get("riskScore", 0),
            gemini_risk_level=data.get("riskLevel", "Unknown"),
            gemini_summary=data.get("summary", ""),
            metadata=metadata,
            status="completed",
        )
        return result.model_dump(mode="json")

    def _parse_timestamp(self, ts: Any) -> float:
        """Convert 'mm:ss', 'hh:mm:ss', or numeric value to float seconds."""
        if isinstance(ts, (int, float)):
            return float(ts)
        if not isinstance(ts, str):
            return 0.0
        parts = ts.split(":")
        try:
            if len(parts) == 2:
                return float(parts[0]) * 60 + float(parts[1])
            if len(parts) == 1:
                return float(parts[0])
            if len(parts) == 3:
                return float(parts[0]) * 3600 + float(parts[1]) * 60 + float(parts[2])
        except ValueError:
            pass
        return 0.0

    def _extract_entities_sync(self, full_text: str) -> Dict[str, List[str]]:
        """Regex-based entity extraction (no spaCy dependency required)."""
        entities: Dict[str, List[str]] = {
            "user_ids": [],
            "amounts": [],
            "dates": [],
            "locations": [],
            "phone_numbers": [],
            "policy_numbers": [],
        }
        entities["user_ids"]       = re.findall(r"\b[A-Z]{2}-\d{4,}\b", full_text)
        entities["amounts"]        = re.findall(r"(?:Rs\.?|₹|\$)\s?[\d,]+(?:\.\d{2})?", full_text)
        entities["dates"]          = re.findall(
            r"\b(?:\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|"
            r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]* \d{1,2},? \d{4})\b",
            full_text,
        )
        entities["phone_numbers"]  = re.findall(r"\b(?:\+91[\s-]?)?\d{10}\b", full_text)
        entities["policy_numbers"] = re.findall(r"\b(?:POL|ULI|KI)\d{6,}\b", full_text)
        return entities

    async def _detect_violations_from_transcript(
        self, transcript: List[Dict[str, Any]]
    ) -> List[CallViolation]:
        """Rule-based violation detection on a plain transcript list."""
        violations: List[CallViolation] = []
        for entry in transcript:
            text_lower = entry.get("text", "").lower()
            ts = float(entry.get("timestamp", 0))
            for phrase in self.PRESSURE_TACTICS_PHRASES:
                if phrase in text_lower:
                    violations.append(CallViolation(
                        type="pressure_tactics",
                        severity="major",
                        timestamp=ts,
                        evidence=entry.get("text", ""),
                        suggested_correction="Avoid urgency language; allow customer unhindered decision time.",
                    ))
            misleading_patterns = [
                "guaranteed return", "no risk", "100% safe", "double your money",
                "pakka milega", "guaranteed mil", "risk nahi",
            ]
            for pattern in misleading_patterns:
                if pattern in text_lower:
                    violations.append(CallViolation(
                        type="misleading_statement",
                        severity="critical",
                        timestamp=ts,
                        evidence=entry.get("text", ""),
                        suggested_correction="Do not make unqualified guarantees. Disclose IRDAI mandated risk factors.",
                    ))
        return violations

    async def _analyse_sentiment(
        self, transcript: List[Dict[str, Any]]
    ) -> Dict[str, SentimentScore]:
        """Simple heuristic sentiment scores (Gemini not required)."""
        positive_words = {"great", "excellent", "happy", "good", "thanks", "appreciate",
                          "accha", "theek", "shukriya", "dhanyavad"}
        negative_words = {"problem", "issue", "unhappy", "bad", "wrong", "worst",
                          "mushkil", "pareshani", "bura"}

        scores: Dict[str, SentimentScore] = {}
        by_speaker: Dict[str, List[str]] = {}
        for entry in transcript:
            spk = entry.get("speaker", "unknown")
            by_speaker.setdefault(spk, []).append(entry.get("text", "").lower())

        for speaker, texts in by_speaker.items():
            joined = " ".join(texts)
            pos = sum(1 for w in positive_words if w in joined)
            neg = sum(1 for w in negative_words if w in joined)
            total = max(pos + neg, 1)
            overall = round((pos - neg) / total, 2)
            scores[speaker] = SentimentScore(overall=overall, trajectory=[overall])

        scores.setdefault("agent",    SentimentScore(overall=0.5, trajectory=[0.5]))
        scores.setdefault("customer", SentimentScore(overall=0.5, trajectory=[0.5]))
        return scores

    async def _generate_business_insights(
        self,
        transcript: List[Dict[str, Any]],
        violations: List[CallViolation],
    ) -> BusinessInsight:
        """Derive call reason, resolution and cross-sell attempts."""
        full_text = " ".join(t.get("text", "") for t in transcript).lower()
        call_reason = "inquiry"
        if "complaint" in full_text or "problem" in full_text or "issue" in full_text:
            call_reason = "complaint"
        elif "support" in full_text or "help" in full_text:
            call_reason = "support"

        resolution = "pending"
        if "thank you" in full_text or "resolved" in full_text or "shukriya" in full_text:
            resolution = "resolved"
        elif "supervisor" in full_text or "escalate" in full_text:
            resolution = "escalated"

        upsell_triggers = ["upgrade", "additional policy", "add-on", "rider", "top-up"]
        cross_sells = [t for t in upsell_triggers if t in full_text]

        return BusinessInsight(
            call_reason=call_reason,
            resolution=resolution,
            cross_sell_attempts=cross_sells,
            recommended_followup="Review flagged violations" if violations else None,
        )

    # ═══════════════════════════════════════════════════════════════════════
    # Chat / Sales helpers
    # ═══════════════════════════════════════════════════════════════════════

    def _detect_language(self, text: str) -> Language:
        """Detect Hindi vs English using lexical patterns and Unicode range."""
        lower = text.lower()
        hindi_count = sum(1 for p in self.HINDI_PATTERNS if p in lower)
        has_devanagari = any("\u0900" <= ch <= "\u097F" for ch in text)
        return Language.HINDI if (hindi_count >= 2 or has_devanagari) else Language.ENGLISH

    def _add_to_history(self, session_id: str, message: ChatMessage) -> None:
        self._conversation_history.setdefault(session_id, []).append(message)

    async def _retrieve_context(self, query: str) -> List[Dict[str, Any]]:
        """
        RAG stub: returns relevant Bajaj Life Insurance service context.
        Replace with a real FAISS / Pinecone vector search in production.
        """
        q_lower = query.lower()
        contexts = [
            {
                "service": "Term Insurance – eSaral Bima",
                "price": "Starting ₹674/month",
                "key_features": ["Pure protection", "Tax benefit u/s 80C", "Online issuance"],
                "disclaimer": "Premiums vary by age, health and sum assured. IRDAI Reg. No. 116.",
            },
            {
                "service": "ULIP – Bajaj Allianz Life Goal Assure",
                "price": "Min ₹2,000/month",
                "key_features": ["Market-linked returns", "Loyalty additions", "Fund switching"],
                "disclaimer": "ULIPs are subject to market risks. Past performance not indicative. "
                               "Please read the fund details carefully before investing.",
            },
            {
                "service": "Endowment – Bajaj Allianz Guaranteed Pension",
                "price": "Customisable",
                "key_features": ["Guaranteed income", "Life cover", "Tax-free maturity"],
                "disclaimer": "Guaranteed benefits as per product brochure; subject to policy terms.",
            },
        ]
        if any(w in q_lower for w in ["term", "protection", "bima", "death"]):
            return [contexts[0]]
        if any(w in q_lower for w in ["ulip", "market", "investment", "fund"]):
            return [contexts[1]]
        if any(w in q_lower for w in ["pension", "retirement", "endowment", "guaranteed"]):
            return [contexts[2]]
        return contexts  # return all if no match

    async def _generate_chat_response(
        self, query: str, context: List[Dict[str, Any]], language: Language
    ) -> str:
        """
        Generate a bilingual (EN/HI) response from retrieved context.
        Falls back to Gemini when available; otherwise uses template strings.
        """
        context_str = json.dumps(context, ensure_ascii=False, indent=2)

        if self._gemini_model:
            sys_prompt = (
                "You are a helpful, bilingual (English/Hindi) insurance sales assistant "
                "for Bajaj Allianz Life Insurance. "
                "Use ONLY the provided context to answer. "
                "Never make guarantees about returns or risk-free claims. "
                "Always mention relevant IRDAI disclaimers."
            )
            user_prompt = (
                f"Context:\n{context_str}\n\n"
                f"Customer query ({'Hindi' if language == Language.HINDI else 'English'}): {query}\n\n"
                f"Reply in {'Hindi' if language == Language.HINDI else 'English'} using the context above."
            )
            try:
                def _blocking() -> str:
                    resp = self._gemini_model.generate_content(
                        [sys_prompt, user_prompt]
                    )
                    return resp.text
                loop = asyncio.get_event_loop()
                return await loop.run_in_executor(None, _blocking)
            except Exception as exc:
                logger.warning(f"Gemini chat call failed, using template: {exc}")

        # Template fallback
        if language == Language.HINDI:
            return (
                "Namaste! Aapka Bajaj Allianz Life Insurance mein swagat hai. "
                "Hum aapko best insurance plan dilanc mein madad karenge. "
                "Kya aap apni umar, aay aur zarurat bata sakte hain? "
                "(Note: Returns market-linked plans mein fluctuate ho sakte hain.)"
            )
        return (
            "Hello! Welcome to Bajaj Allianz Life Insurance. "
            "I am happy to help you find the right plan. "
            "Could you share your age, income, and key requirement? "
            "(Note: ULIPs are subject to market risk; read the scheme information carefully.)"
        )

    async def _apply_guardrails(self, response: str) -> str:
        """Replace prohibited claims with compliant alternatives."""
        lower = response.lower()
        for claim in self.PROHIBITED_CLAIMS:
            if claim in lower:
                response = re.sub(
                    re.escape(claim), "results subject to individual circumstances",
                    response, flags=re.IGNORECASE,
                )
        return response

    async def _extract_profile(self, session_id: str) -> CustomerProfile:
        """Extract structured customer profile from conversation history."""
        if session_id not in self._customer_profiles:
            self._customer_profiles[session_id] = CustomerProfile()
        profile = self._customer_profiles[session_id]
        history = self._conversation_history.get(session_id, [])
        full_text = " ".join(m.content for m in history).lower()

        # Age
        if not profile.age:
            m = re.search(r"(?:i am|main|meri umar|age is|aged?)\s*(\d{2})", full_text)
            if not m:
                m = re.search(r"(\d{2})\s*(?:years?|saal|yrs?)", full_text)
            if m:
                profile.age = int(m.group(1))

        # Budget
        if not profile.budget_estimate:
            m = re.search(r"(\d+)\s*(?:lakh|thousand|k|000)", full_text)
            if m:
                profile.budget_estimate = int(m.group(1))

        # Annual income (explicit)
        if not profile.annual_income:
            m = re.search(r"(?:income|salary|earn)[^\d]*(\d+)\s*(?:lakh|lac)?", full_text)
            if m:
                profile.annual_income = int(m.group(1))

        # Occupation keywords
        if not profile.occupation:
            occ_keywords = list(self.OCCUPATION_WEIGHT.keys()) + [
                "doctor", "lawyer", "professor", "businessman", "homemaker"
            ]
            for occ in occ_keywords:
                if occ in full_text:
                    profile.occupation = occ
                    break

        self._customer_profiles[session_id] = profile
        return profile

    def _has_minimum_profile(self, profile: CustomerProfile) -> bool:
        return profile.age is not None

    async def _assess_lead(self, profile: CustomerProfile) -> LeadAssessment:
        """Score lead quality based on age, occupation, and budget."""
        factors: List[str] = []
        score = 0.5

        # Age factor
        age = profile.age or 30
        if 25 <= age <= 50:
            score += 0.2
            factors.append("prime demographic (25-50)")
        elif age < 25:
            score += 0.05
            factors.append("young professional – long horizon")
        else:
            score -= 0.1
            factors.append("senior profile – niche plans needed")

        # Budget factor
        if profile.budget_estimate:
            if profile.budget_estimate >= 5:
                score += 0.15
                factors.append("high budget (≥5L)")
            elif profile.budget_estimate >= 2:
                score += 0.05
                factors.append("medium budget (2-5L)")

        # Occupation factor
        occ = (profile.occupation or "office").lower()
        occ_weight = next(
            (w for key, w in self.OCCUPATION_WEIGHT.items() if key in occ), 1.0
        )
        score *= occ_weight
        factors.append(f"occupation multiplier: {occ_weight}")
        score = round(min(max(score, 0.0), 1.0), 3)

        if score > 0.8:
            category = LeadCategory.QUALIFIED
        elif score > 0.5:
            category = LeadCategory.FOLLOWUP
        elif score > 0.3:
            category = LeadCategory.REFER
        else:
            category = LeadCategory.DISQUALIFIED

        return LeadAssessment(
            score=score,
            category=category,
            factors=factors,
            priority_score=round(score * 100, 1),
            recommended_actions=self._lead_actions(category),
        )

    def _lead_actions(self, category: LeadCategory) -> List[str]:
        return {
            LeadCategory.QUALIFIED:    ["Immediate sales follow-up", "Schedule product demo"],
            LeadCategory.FOLLOWUP:     ["Send product brochure", "Follow up in 3 days"],
            LeadCategory.REFER:        ["Refer to digital nurture", "Email product comparison"],
            LeadCategory.DISQUALIFIED: ["Automated email sequence"],
        }.get(category, [])

    async def _get_recommendations(
        self, profile: CustomerProfile, query: str
    ) -> List[ServiceRecommendation]:
        """Return top Bajaj Life plans matching the customer profile."""
        recommendations: List[ServiceRecommendation] = []
        age = profile.age or 30
        budget = profile.budget_estimate or 0

        if age <= 40:
            recommendations.append(ServiceRecommendation(
                item_name="Bajaj Allianz Life eSaral Bima (Term Plan)",
                price_estimate="Starting ₹674/month",
                specifications="Pure life cover, online issuance, tax benefit u/s 80C",
                suitability_score=0.90,
            ))
        if budget >= 2 or "ulip" in query.lower() or "investment" in query.lower():
            recommendations.append(ServiceRecommendation(
                item_name="Bajaj Allianz Life Goal Assure (ULIP)",
                price_estimate="Min ₹2,000/month",
                specifications="Market-linked growth, loyalty additions, 4 fund options",
                suitability_score=0.80,
            ))
        if age >= 40 or "pension" in query.lower() or "retirement" in query.lower():
            recommendations.append(ServiceRecommendation(
                item_name="Bajaj Allianz Guaranteed Pension Goal",
                price_estimate="Customisable premium",
                specifications="Guaranteed lifetime annuity, corpus protection",
                suitability_score=0.85,
            ))
        return recommendations or [
            ServiceRecommendation(
                item_name="Bajaj Allianz Life Smart Protect Goal",
                price_estimate="Starting ₹500/month",
                specifications="Comprehensive life cover with return-of-premium option",
                suitability_score=0.75,
            )
        ]

    # ═══════════════════════════════════════════════════════════════════════
    # Underwriting helpers
    # ═══════════════════════════════════════════════════════════════════════

    async def _analyse_document(
        self, doc_text: str, filename: str
    ) -> Optional[RiskAnalysis]:
        """Send proposal text to Gemini and parse the underwriting verdict."""
        prompt = f"""
You are a senior underwriter at Bajaj Allianz Life Insurance.
Analyse the following insurance proposal document: `{filename}`

DOCUMENT TEXT:
{doc_text[:12000]}   ← (truncated to 12 000 chars)

Return ONLY a valid JSON object with this structure:
{{
  "verdict": "approve" | "reject" | "refer",
  "confidence": <0.0-1.0>,
  "compliance_score": <0.0-100.0>,
  "summary": "<concise underwriting summary>",
  "risk_factors": [
    {{
      "factor": "<name>",
      "severity": "low" | "medium" | "high",
      "description": "<details>",
      "recommendation": "<action>"
    }}
  ],
  "evidence": [
    {{
      "page_number": <int or null>,
      "section": "<section name>",
      "text_snippet": "<relevant extract>",
      "relevance": "<why it matters>"
    }}
  ],
  "premium_loading": <percentage or null>,
  "special_conditions": ["<condition>"]
}}
"""
        if self._gemini_model:
            try:
                def _blocking() -> str:
                    resp = self._gemini_model.generate_content(
                        [self.UNDERWRITING_SYSTEM_PROMPT, prompt],
                        generation_config={"response_mime_type": "application/json"},
                    )
                    return resp.text

                loop = asyncio.get_event_loop()
                raw = await loop.run_in_executor(None, _blocking)
                return self._parse_underwriting_response(raw)
            except Exception as exc:
                logger.error(f"Gemini underwriting call failed: {exc}")

        # Fallback: deterministic heuristic verdict
        return self._heuristic_underwriting(doc_text)

    def _parse_underwriting_response(self, raw: str) -> RiskAnalysis:
        """Parse Gemini underwriting JSON into RiskAnalysis."""
        cleaned = raw.strip()
        for prefix in ("```json", "```"):
            if cleaned.startswith(prefix):
                cleaned = cleaned[len(prefix):]
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3]
        cleaned = re.sub(r",\s*([}\]])", r"\1", cleaned.strip())

        try:
            data = json.loads(cleaned)
        except json.JSONDecodeError as exc:
            logger.error(f"Failed to parse underwriting JSON: {exc}")
            return self._heuristic_underwriting("")

        risk_factors = [
            RiskFactor(
                factor=rf.get("factor", ""),
                severity=rf.get("severity", "low"),
                description=rf.get("description", ""),
                recommendation=rf.get("recommendation"),
            )
            for rf in data.get("risk_factors", [])
        ]
        evidence = [
            EvidenceItem(
                page_number=ev.get("page_number"),
                section=ev.get("section"),
                text_snippet=ev.get("text_snippet", ""),
                relevance=ev.get("relevance"),
            )
            for ev in data.get("evidence", [])
        ]
        return RiskAnalysis(
            verdict=data.get("verdict", "refer"),
            confidence=float(data.get("confidence", 0.5)),
            compliance_score=float(data.get("compliance_score", 50.0)),
            summary=data.get("summary", ""),
            risk_factors=risk_factors,
            evidence=evidence,
            premium_loading=data.get("premium_loading"),
            special_conditions=data.get("special_conditions", []),
        )

    def _heuristic_underwriting(self, doc_text: str) -> RiskAnalysis:
        """Simple rule-based fallback underwriting when Gemini is absent."""
        text_lower = doc_text.lower()
        risk_factors: List[RiskFactor] = []
        score = 75.0

        high_risk_conditions = [
            "critical illness", "HIV", "cancer", "diabetes", "heart disease",
            "stroke", "smoker", "hazardous occupation",
        ]
        for cond in high_risk_conditions:
            if cond.lower() in text_lower:
                risk_factors.append(RiskFactor(
                    factor=cond,
                    severity="high",
                    description=f"Applicant mentions '{cond}' — requires medical underwriting.",
                    recommendation="Obtain medical reports before issuance.",
                ))
                score -= 10

        verdict = "approve" if score >= 70 else ("refer" if score >= 50 else "reject")

        return RiskAnalysis(
            verdict=verdict,
            confidence=0.6,
            compliance_score=max(score, 0.0),
            summary=(
                f"Heuristic underwriting completed (Gemini unavailable). "
                f"Score: {score:.1f} → {verdict.upper()}. "
                f"{len(risk_factors)} risk factor(s) detected."
            ),
            risk_factors=risk_factors,
            evidence=[],
            premium_loading=10.0 if risk_factors else None,
            special_conditions=["Manual review recommended"] if risk_factors else [],
        )

    # ═══════════════════════════════════════════════════════════════════════
    # Convenience wrappers (direct method access without graph)
    # ═══════════════════════════════════════════════════════════════════════

    async def audit_audio(
        self,
        audio_bytes: bytes,
        mime_type: str = "audio/wav",
        call_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Shortcut: directly audit an audio file.

        Args:
            audio_bytes: Raw audio bytes.
            mime_type: MIME type (e.g. 'audio/wav', 'audio/mpeg').
            call_id: Optional identifier for the call.

        Returns:
            VoiceAnalysisResult as dict.
        """
        audio_b64 = base64.b64encode(audio_bytes).decode("utf-8")
        result = await self.run({
            "mode": AgentMode.VOICE,
            "audio_bytes_b64": audio_b64,
            "mime_type": mime_type,
            "call_id": call_id or f"call_{datetime.now().timestamp()}",
        })
        return result.get("voice_result", result)

    async def chat(
        self,
        message: str,
        session_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Shortcut: send a bilingual chat message.

        Args:
            message: Customer message in English or Hindi.
            session_id: Session identifier (auto-generated if not provided).

        Returns:
            SalesAgentResponse as dict.
        """
        result = await self.run({
            "mode": AgentMode.CHAT,
            "customer_message": message,
            "session_id": session_id or f"ses_{uuid.uuid4().hex[:8]}",
        })
        return result.get("sales_result", result)

    async def underwrite(
        self,
        document_text: str,
        filename: str = "document",
    ) -> Dict[str, Any]:
        """
        Shortcut: run underwriting analysis on extracted document text.

        Args:
            document_text: Full text content of the proposal/application.
            filename: Original filename (for logging/records).

        Returns:
            RiskAnalysis as dict.
        """
        result = await self.run({
            "mode": AgentMode.UNDERWRITING,
            "document_text": document_text,
            "document_filename": filename,
        })
        return result.get("underwriting_result", result)


# ─── singleton for direct import ──────────────────────────────────────────
agent = VoiceSalesUnderwritingAgent()
