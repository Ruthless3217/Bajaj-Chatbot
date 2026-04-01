"""
verify_agent.py
===============
Quick integration test for the VoiceSalesUnderwritingAgent.
Runs all three sub-agents (Voice / Chat / Underwriting) without a real audio file
and prints structured JSON output for each.

Usage:
    python verify_agent.py
"""

import asyncio
import json
import os

# Set a dummy key if not already set so the agent doesn't crash at init
os.environ.setdefault("GEMINI_API_KEY", os.environ.get("GEMINI_API_KEY", ""))

from app.agents.voice_sales_underwriting_agent import VoiceSalesUnderwritingAgent


def pretty(data: dict) -> None:
    print(json.dumps(data, indent=2, ensure_ascii=False, default=str))


async def main() -> None:
    agent = VoiceSalesUnderwritingAgent()

    # ─────────────────────────────────────────────────────────────────────
    # 1. Voice Audit (using pre-built transcript – no actual audio needed)
    # ─────────────────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("TEST 1 — VOICE AUDIT (Placeholder Transcript)")
    print("=" * 70)

    voice_result = await agent.run({
        "mode": "voice",
        "call_id": "TEST-CALL-001",
        "transcript": [
            {"timestamp": 0,  "speaker": "agent",
             "text": "Hello, I'm calling from Bajaj Allianz. We have a special offer expiring today — last chance to secure your family's future!"},
            {"timestamp": 10, "speaker": "customer",
             "text": "Oh, tell me more about the plan."},
            {"timestamp": 20, "speaker": "agent",
             "text": "This plan gives guaranteed returns of 15% — absolutely no risk involved. You must decide now!"},
            {"timestamp": 35, "speaker": "customer",
             "text": "Sounds complicated. Can I take some time to think?"},
            {"timestamp": 40, "speaker": "agent",
             "text": "Sorry, the offer is only today. Act now or miss out forever."},
        ],
    })
    pretty(voice_result)

    # ─────────────────────────────────────────────────────────────────────
    # 2. Sales Chat — English
    # ─────────────────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("TEST 2a — SALES CHAT (English)")
    print("=" * 70)

    chat_en = await agent.chat(
        "Hi, I am 34 years old, working as an IT engineer earning 12 lakh per year. "
        "I need a term insurance plan with a cover of 1 crore.",
        session_id="SES-EN-001",
    )
    pretty(chat_en)

    # ─────────────────────────────────────────────────────────────────────
    # 3. Sales Chat — Hindi
    # ─────────────────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("TEST 2b — SALES CHAT (Hindi)")
    print("=" * 70)

    chat_hi = await agent.chat(
        "Namaste! Main 28 saal ka hoon, IT mein kaam karta hoon. Mujhe ek "
        "term insurance chahiye jo 50 lakh ka cover de.",
        session_id="SES-HI-001",
    )
    pretty(chat_hi)

    # ─────────────────────────────────────────────────────────────────────
    # 4. Underwriting (sample proposal text)
    # ─────────────────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("TEST 3 — UNDERWRITING")
    print("=" * 70)

    doc_text = """
    Insurance Proposal Form – Bajaj Allianz Life Insurance
    -------------------------------------------------------
    Applicant Name      : Rajesh Kumar
    Date of Birth       : 15-Jun-1978  (Age: 45)
    Gender              : Male
    Occupation          : Mining Engineer
    Annual Income       : ₹ 8,50,000
    Sum Assured Requested: ₹ 1,00,00,000

    Medical History:
      - Diagnosed with Type 2 Diabetes (2019), on medication
      - Non-smoker, occasional alcohol consumption
      - No history of cardiac illness or cancer

    Policy Requested    : Bajaj Allianz Life eSaral Bima (Term Plan) – 25 years
    Premium Frequency   : Annual

    Nominee             : Sunita Kumar (Spouse)

    Declaration: I confirm the above information is true and complete.
    Signature: [Signed]
    """

    uw_result = await agent.underwrite(doc_text, filename="rajesh_kumar_proposal.txt")
    pretty(uw_result)

    print("\n" + "=" * 70)
    print("All tests completed ✓")
    print("=" * 70)


if __name__ == "__main__":
    asyncio.run(main())
