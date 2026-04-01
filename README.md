# Voice + Sales & Underwriting Agent

A single, unified AI agent merging the capabilities of the **Voice Audit Agent** and the **Sales & Underwriting Agent** from the [compliance-agent-poc](https://github.com/Thunderk3g/compliance-agent-poc) repository.

---

## Features

| Capability | Details |
|---|---|
| 🎙️ **Voice Audit** | Upload audio → Gemini transcribes and performs IRDAI compliance analysis |
| 💬 **Bilingual Chat** | English / Hindi sales chat with RAG-style product context retrieval |
| 🧮 **Lead Scoring** | Extracts age, income, occupation from conversation and scores lead quality |
| 📄 **Underwriting** | Analyses proposal document text for risk factors via Gemini |
| 🛡️ **Guardrails** | Filters out prohibited sales claims (guaranteed returns, no-risk, etc.) |
| 🔗 **LangGraph** | All pipelines orchestrated as compiled state-machines |

---

## Project Structure

```
Bajaj Chatbot/
├── app/
│   ├── agents/
│   │   └── voice_sales_underwriting_agent.py  ← Combined agent (main file)
│   ├── schemas/
│   │   └── agent_schemas.py                   ← All Pydantic data models
│   ├── api/
│   │   └── routes.py                          ← FastAPI endpoints
│   ├── config.py                              ← Settings (pydantic-settings)
│   └── main.py                               ← FastAPI app entry point
├── verify_agent.py                           ← Integration test script
├── requirements.txt
├── .env.example
└── README.md
```

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure environment

```bash
copy .env.example .env
# Edit .env and set GEMINI_API_KEY=<your key>
```

### 3. Run the server

```bash
python -m uvicorn app.main:app --reload
```

Open **http://localhost:8000/docs** for the interactive Swagger UI.

---

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET`  | `/api/v1/agent/health` | Health check |
| `POST` | `/api/v1/agent/run` | Auto-detect mode and dispatch |
| `POST` | `/api/v1/agent/voice/audit` | Upload audio file (multipart) |
| `POST` | `/api/v1/agent/chat` | Bilingual insurance chat |
| `POST` | `/api/v1/agent/underwrite` | Document underwriting |

---

## Example Requests

### Voice Audit (multipart upload)
```bash
curl -X POST http://localhost:8000/api/v1/agent/voice/audit \
  -F "file=@call_recording.wav"
```

### Sales Chat
```bash
curl -X POST http://localhost:8000/api/v1/agent/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "Namaste, mujhe term insurance chahiye", "session_id": "u001"}'
```

### Underwriting
```bash
curl -X POST http://localhost:8000/api/v1/agent/underwrite \
  -H "Content-Type: application/json" \
  -d '{"document_text": "Applicant: John Doe, Age: 35, Occupation: IT Engineer …", "filename": "proposal.txt"}'
```

---

## Verification

Run the built-in integration test (no real audio required):

```bash
python verify_agent.py
```

---

## LangGraph Architecture

```
Input
  │
  ▼
detect_mode ──────────────────────────────────────────────────┐
  │                                                           │
  ├─ VOICE ──► transcribe_audio ──► analyse_voice ──────────►│
  │                                                           │
  ├─ CHAT  ──► run_chat ──► assess_lead ────────────────────►│
  │                                                           │
  └─ UNDERWRITING ──► run_underwriting ─────────────────────►│
                                                              │
                                                    aggregate_output
                                                              │
                                                            END
```

---

## Environment Variables

| Variable | Required | Description |
|---|---|---|
| `GEMINI_API_KEY` | ✅ | Google Gemini API key |
| `LANGCHAIN_API_KEY` | ❌ | LangSmith observability (optional) |
| `LANGCHAIN_TRACING_V2` | ❌ | Enable LangSmith tracing (`true`/`false`) |
| `LANGCHAIN_PROJECT` | ❌ | LangSmith project name |

---

## Dependencies

- **LangGraph** – State-machine orchestration
- **Google Gemini** (`gemini-2.0-flash`) – Audio transcription, bilingual chat, underwriting
- **FastAPI + Uvicorn** – REST API server
- **Pydantic v2** – Data validation and serialisation
