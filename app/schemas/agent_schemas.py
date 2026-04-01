"""
Shared Pydantic schemas for the Voice + Sales & Underwriting Agent.
Covers all input/output models for the combined agent.
"""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel
from datetime import datetime
from enum import Enum


# ---------------------------------------------------------------------------
# Shared
# ---------------------------------------------------------------------------

class Language(str, Enum):
    ENGLISH = "en"
    HINDI = "hi"


# ---------------------------------------------------------------------------
# Voice Audit Schemas
# ---------------------------------------------------------------------------

class SentimentScore(BaseModel):
    """Sentiment analysis result for a speaker."""
    overall: float       # -1.0 to +1.0
    trajectory: List[float] = []


class ExtractedEntity(BaseModel):
    """Named entity extracted from a call."""
    entity_type: str    # USER_ID, DATE, LOCATION, AMOUNT, etc.
    value: str
    timestamp: Optional[float] = None


class CallViolation(BaseModel):
    """Detected compliance violation in call."""
    type: str            # e.g., misleading_statement, pressure_tactics, script_deviation
    severity: str        # critical | major | minor
    timestamp: float     # seconds into the call
    evidence: str        # exact quote
    suggested_correction: Optional[str] = None


class BusinessInsight(BaseModel):
    """Business context extracted from a call."""
    call_reason: str                          # inquiry | complaint | support | other
    resolution: str                           # resolved | escalated | pending
    cross_sell_attempts: List[str] = []
    recommended_followup: Optional[str] = None


class VoiceAnalysisResult(BaseModel):
    """Complete analysis result for an audio call."""
    call_id: str
    duration_seconds: float
    speakers: List[str]
    transcript: List[Dict[str, Any]]
    sentiment_analysis: Dict[str, SentimentScore]
    extracted_entities: Dict[str, List[str]]
    violations: List[CallViolation]
    business_insights: BusinessInsight
    # Gemini-exclusive enrichment fields
    gemini_risk_score: Optional[int] = None          # 0-100
    gemini_risk_level: Optional[str] = None          # Low | Medium | High
    gemini_summary: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None
    status: str = "completed"


# ---------------------------------------------------------------------------
# Sales & Lead Schemas
# ---------------------------------------------------------------------------

class LeadCategory(str, Enum):
    QUALIFIED = "qualified"
    FOLLOWUP = "followup"
    REFER = "refer"
    DISQUALIFIED = "disqualified"


class CustomerProfile(BaseModel):
    """Customer profile extracted from the conversation."""
    age: Optional[int] = None
    gender: Optional[str] = None
    annual_income: Optional[int] = None
    occupation: Optional[str] = None
    special_requirements: List[str] = []
    budget_estimate: Optional[int] = None


class LeadAssessment(BaseModel):
    """Lead quality assessment result."""
    score: float                            # 0 to 1; higher = better lead
    category: LeadCategory
    factors: List[str]
    priority_score: float                   # 0 to 100
    recommended_actions: List[str] = []


class ServiceRecommendation(BaseModel):
    """Recommended service for the customer."""
    item_name: str
    price_estimate: str
    specifications: str
    suitability_score: float                 # 0 to 1


class ChatMessage(BaseModel):
    """Single message in a chat session."""
    role: str                               # user | assistant
    content: str
    timestamp: datetime
    language: Language


class SalesAgentResponse(BaseModel):
    """Complete response from the Sales sub-agent."""
    session_id: str
    language: Language
    messages: List[ChatMessage]
    extracted_profile: Optional[CustomerProfile] = None
    lead_assessment: Optional[LeadAssessment] = None
    service_recommendations: List[ServiceRecommendation] = []
    compliance_flags: List[str] = []


# ---------------------------------------------------------------------------
# Underwriting Schemas
# ---------------------------------------------------------------------------

class EvidenceItem(BaseModel):
    """Supporting evidence extracted during underwriting."""
    page_number: Optional[int] = None
    section: Optional[str] = None
    text_snippet: str
    relevance: Optional[str] = None


class RiskFactor(BaseModel):
    """Individual risk factor identified in an application."""
    factor: str
    severity: str       # low | medium | high
    description: str
    recommendation: Optional[str] = None


class RiskAnalysis(BaseModel):
    """Full underwriting risk-analysis output."""
    verdict: str                            # approve | reject | refer
    confidence: float                       # 0.0 to 1.0
    compliance_score: float                 # 0.0 to 100.0
    summary: str
    risk_factors: List[RiskFactor] = []
    evidence: List[EvidenceItem] = []
    premium_loading: Optional[float] = None
    special_conditions: List[str] = []


# ---------------------------------------------------------------------------
# Combined Agent Request / Response
# ---------------------------------------------------------------------------

class AgentMode(str, Enum):
    VOICE = "voice"          # Audio call audit
    CHAT = "chat"            # Bilingual sales chat
    UNDERWRITING = "underwriting"  # Document risk analysis


class CombinedAgentRequest(BaseModel):
    """
    Unified request schema for the VoiceSalesUnderwritingAgent.
    Set `mode` to select which sub-agent to invoke, or leave it blank for
    auto-detection.
    """
    mode: Optional[AgentMode] = None

    # Voice fields
    call_id: Optional[str] = None
    audio_bytes_b64: Optional[str] = None       # base64-encoded audio
    mime_type: Optional[str] = "audio/wav"
    transcript: Optional[List[Dict[str, Any]]] = None  # pre-built transcript

    # Chat fields
    session_id: Optional[str] = None
    customer_message: Optional[str] = None

    # Underwriting fields
    document_text: Optional[str] = None         # extracted document text
    document_filename: Optional[str] = None


class CombinedAgentResponse(BaseModel):
    """
    Unified response from the VoiceSalesUnderwritingAgent.
    Only the fields relevant to the dispatched mode are populated.
    """
    mode: Optional[AgentMode] = None
    status: str = "completed"
    error: Optional[str] = None

    # Voice
    voice_result: Optional[Dict[str, Any]] = None

    # Chat / Sales
    sales_result: Optional[Dict[str, Any]] = None

    # Underwriting
    underwriting_result: Optional[Dict[str, Any]] = None
