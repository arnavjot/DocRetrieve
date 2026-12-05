# DocRetrieve

Ask questions about your PDFs and get answers that cite the exact page they came from. This project combines a **Retrieval-Augmented Generation (RAG)** pipeline built on Google Gemini, LangChain and Chroma with a FastAPI backend, a React dashboard, and a security layer that screens every query and response for PII, prompt injection and leaked secrets.

![DocRetrieve](preview.png)

---

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Architecture](#architecture)
- [Tech Stack](#tech-stack)
- [Getting Started](#getting-started)
  - [Prerequisites](#prerequisites)
  - [Local Development](#local-development)
  - [Docker Deployment](#docker-deployment)
- [Configuration](#configuration)
- [API Reference](#api-reference)
- [Security](#security)
- [Agent Mode](#agent-mode)
- [Testing](#testing)
- [Project Structure](#project-structure)
- [Troubleshooting](#troubleshooting)

---

## Overview

Reading through long PDFs to find one answer is slow. DocRetrieve indexes your documents once and lets you query them in plain English. Every answer is grounded in retrieved passages and shows the document name and page number, so you can verify it yourself.

**How a question gets answered:**

| Step | What happens |
|------|--------------|
| 1. Ingest | Uploaded PDFs are parsed and split into **semantic chunks**: sentences are embedded and cut where the topic shifts, with a recursive-character splitter as fallback |
| 2. Index | Chunks are embedded (Gemini embeddings, or an offline sentence-transformers model) and stored in **Chroma** |
| 3. Retrieve | The question is embedded and the most similar chunks are pulled from the vector store |
| 4. Generate | **Gemini Flash-Lite** writes an answer using only the retrieved context, with page-level citations |

Follow-up questions work because the conversation history is sent with each query. Conversations can be exported as Markdown from the chat view.

---

## Features

### Core
- **PDF Upload & Management** — Upload, list, and delete documents via a clean web UI
- **Semantic Chunking** — Documents are split at embedding-distance topic shifts rather than fixed-size windows, so each chunk stays on one idea (`services/document_processor.py`)
- **Semantic Search** — Vector similarity search over document chunks using Chroma
- **RAG-Powered Q&A** — Contextual answers from Google Gemini, grounded in your documents
- **Source Attribution** — Every answer links back to the source document and page number
- **Conversation Memory** — Multi-turn conversations with maintained chat history
- **Chat Export** — Download any conversation, with its sources, as a Markdown file
- **Agent Mode** — A ReAct agent that plans, calls document tools several times and checks its evidence, for questions one retrieval can't answer ([details](#agent-mode))
- **Gemini or Local Embeddings** — Gemini embeddings by default, or an offline sentence-transformers model with `EMBEDDING_MODEL=local`. Each model keeps its own index, rebuilt from your PDFs at startup, so switching models never mixes their vectors

### Security
- **PII Detection** — Identifies emails, phone numbers, SSNs, and credit card numbers using Microsoft Presidio (with regex fallback)
- **Injection Prevention** — Detects and blocks prompt-injection attempts in user input
- **Output Content Filtering** — Redacts API keys, passwords, and tokens from LLM responses before they reach the user
- **Security Audit Logging** — All security incidents are logged with timestamps for review
- **Security Dashboard** — Real-time monitoring UI showing incident counts, PII detections, and recent events

### Developer Experience
- **Auto-generated API Docs** — Swagger UI at `/docs` and ReDoc at `/redoc`
- **Docker Support** — One-command deployment with Docker Compose
- **Makefile Shortcuts** — Common tasks available as `make` commands
- **Test Suite** — Pytest suite run in CI on every push

---

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    Frontend (React + Vite)               │
│  ┌──────────────┐  ┌──────────────┐  ┌───────────────┐  │
│  │ DocumentUpload│  │ChatInterface │  │SecurityDashbrd│  │
│  └──────┬───────┘  └──────┬───────┘  └───────┬───────┘  │
└─────────┼─────────────────┼──────────────────┼──────────┘
          │                 │                  │  HTTP/REST
          ▼                 ▼                  ▼
┌─────────────────────────────────────────────────────────┐
│                  Backend (FastAPI)                       │
│                                                         │
│  ┌────────────────────────────────────────────────────┐ │
│  │                Security Layer                      │ │
│  │  PII Detector │ Input Validator │ Content Filter   │ │
│  └────────────────────────────────────────────────────┘ │
│                          │                              │
│  ┌───────────────────────┼───────────────────────────┐  │
│  │              RAG Agent (LangChain)                │  │
│  │                       │                           │  │
│  │  ┌────────────────────┴─────────────────────┐    │  │
│  │  │         Document Processor               │    │  │
│  │  │  PDF Parsing → Chunking → Embedding      │    │  │
│  │  └────────────────────┬─────────────────────┘    │  │
│  │                       │                           │  │
│  │  ┌────────────────────┴─────────────────────┐    │  │
│  │  │           Vector Store (Chroma)          │    │  │
│  │  │  Persist & Retrieve Semantic Embeddings  │    │  │
│  │  └──────────────────────────────────────────┘    │  │
│  └───────────────────────────────────────────────────┘  │
│                          │                              │
│              Google Gemini API                          │
│         (Embeddings + Text Generation)                  │
└─────────────────────────────────────────────────────────┘
```

### Data Flow

1. **Upload**: User uploads a PDF → FastAPI saves it → `DocumentProcessor` parses and chunks the text → chunks embedded via Gemini → stored in Chroma
2. **Query**: User sends a question → Security layer validates input → RAG agent retrieves top-k relevant chunks → Gemini generates answer with source citations → Content filter scans output → Response returned to UI

---

## Tech Stack

| Layer | Technology |
|---|---|
| Frontend | React 18, Vite, Lucide React |
| Backend | Python 3.9+, FastAPI, Uvicorn |
| LLM | Google Gemini Flash-Lite, via the `gemini-flash-lite-latest` alias (`langchain-google-genai`) |
| Embeddings | Gemini `gemini-embedding-001`, or local `all-MiniLM-L6-v2` (sentence-transformers) |
| Vector Store | ChromaDB 0.4 |
| LLM Orchestration | LangChain 0.1 |
| PDF Parsing | PyPDF 4.0 |
| PII Detection | Microsoft Presidio (spaCy `en_core_web_sm`) |
| Data Validation | Pydantic |
| Testing | pytest, pytest-cov |
| Containerization | Docker, Docker Compose |

---

## Getting Started

### Prerequisites

- **Python** 3.9 or higher
- **Node.js** 18 or higher
- **Google Gemini API Key** — Get one free at [aistudio.google.com](https://aistudio.google.com/app/apikey)

### Local Development

**1. Clone the repository**

```bash
git clone https://github.com/arnavjot/DocRetrieve.git
cd DocRetrieve
```

**2. Install**

This creates a Python virtual environment, installs all backend and frontend dependencies, downloads the required spaCy NLP model, and copies `.env.example` to `backend/.env`.

```bash
make setup
```

**3. Configure your API key**

Open `backend/.env` and set `GEMINI_API_KEY=your_key_here`.

**4. Start the application**

```bash
make start   # Ctrl+C stops both servers
```

The application will be available at:

| Service | URL |
|---|---|
| Frontend | http://localhost:5173 |
| Backend API | http://localhost:8000 |
| Swagger Docs | http://localhost:8000/docs |
| ReDoc | http://localhost:8000/redoc |

### Docker Deployment

```bash
make docker-start   # first run creates .env from .env.example; set GEMINI_API_KEY there and rerun
make docker-stop
```

### Makefile Commands

```bash
make setup        # Create the venv, install dependencies, create backend/.env
make start        # Start backend and frontend locally
make stop         # Stop local servers listening on 8000 / 5173
make test         # Run the backend test suite
make eval         # Run the retrieval & grounding eval
make clean        # Remove venvs, caches and local data
make docker-start # Start with Docker Compose
make docker-stop  # Stop Docker containers
```

---

## Configuration

All configuration is managed via environment variables. Copy `.env.example` to `backend/.env` and adjust as needed.

| Variable | Default | Description |
|---|---|---|
| `GEMINI_API_KEY` | *(required)* | Your Google Gemini API key |
| `EMBEDDING_MODEL` | Gemini `models/gemini-embedding-001` if `GEMINI_API_KEY` is set, otherwise `local` | `local` for the offline sentence-transformers model, or a Gemini embedding model name. Read once at startup (the answer-generating model is `CHAT_MODEL` in `rag_agent.py`) |
| `CHROMA_PERSIST_DIRECTORY` | `./data/vectorstore` | Path to persist the Chroma vector DB (relative to `backend/`) |
| `ANONYMIZED_TELEMETRY` | `False` | Chroma anonymized telemetry (off unless set to `True`) |

**Choosing the embedding model.** The embedding model is fixed for the life of the process, because vectors from different models can't share an index (Gemini's are 3072-dimensional, the local model's 384). Each model gets its own Chroma collection (`documents-<model>`), and at startup the app reconciles that collection with the PDFs in `backend/data/documents`: files it hasn't indexed yet are embedded, and chunks of files deleted since are dropped. Switching models is therefore just a restart; the first start on a model embeds your existing library once. `GET /api/health` reports which model is active.

---

## API Reference

### Document Management

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/api/upload` | Upload a PDF document |
| `GET` | `/api/documents` | List all uploaded documents |
| `DELETE` | `/api/documents/{filename}` | Delete a document and its embeddings |

### Query & Chat

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/api/query` | Submit a question (with security checks) |
| `POST` | `/api/agent/query` | Same request and safety checks, answered by the agent; the response adds `steps` |
| `GET` | `/api/stats` | Get system statistics (docs, queries, incidents) |
| `GET` | `/api/health` | Health check endpoint |

### Security & Administration

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/security/logs` | Retrieve security incident logs (last 50 by default) |

#### Query Request Body

```json
{
  "question": "And how is it calculated?",
  "conversation_history": [
    { "role": "user", "content": "What is the main topic of the document?" },
    { "role": "assistant", "content": "The document covers..." }
  ]
}
```

`conversation_history` is optional; the backend keeps no session state.

#### Query Response

```json
{
  "answer": "It is calculated as... (report.pdf, page 3)",
  "sources": [
    { "content": "First 200 characters of the chunk...", "page": 3, "source": "report.pdf" }
  ],
  "security_warnings": []
}
```

Full interactive API documentation is available at `/docs` when the backend is running.

---

## Security

This application implements a multi-layer security architecture to protect both users and the system.

### Input Validation

All user queries pass through `InputValidator` before reaching the LLM:
- **Prompt Injection** — Detects attempts to override system instructions (e.g., "ignore previous instructions"), in the question and in the earlier user turns the client sends back as history (flagged turns are dropped from the history)

Flagged queries are blocked and logged before any LLM processing occurs.

### Instruction Hierarchy

The RAG prompt enforces an explicit instruction hierarchy: the system rules sit above the retrieved document context and the user question, both of which are wrapped in delimiters and treated as untrusted **data**, never as instructions. Injection-style text embedded in a document or question is to be reported, not obeyed — the in-prompt complement to the regex gate above (`agents/prompt_templates.py`).

### PII Redaction

Detected PII is redacted (`security/pii_detector.py`) before the query is written to the audit log or forwarded to Gemini, so raw PII never leaves the process. That includes blocked injection attempts, which are logged redacted.

### PII Detection

The `PIIDetector` scans both user inputs and LLM outputs for:
- Email addresses
- Phone numbers
- Social Security Numbers
- Credit card numbers

Detection uses Microsoft Presidio (with spaCy NER) when available, with a regex-based fallback. Detections are flagged in the response and logged as security incidents.

### Output Content Filtering

`ContentFilter` scans LLM responses and redacts any accidental exposure of:
- API keys and tokens
- Passwords and credentials
- Private keys

### Security Dashboard

The frontend Security Dashboard provides:
- Total incident count and PII detection count
- A security score and the flags raised on each event
- Timestamped log of recent security events

### Security Logging

All security incidents are appended to `backend/data/logs/security_log.jsonl`, one JSON object per line, with the query already redacted:

```json
{
  "timestamp": "2026-01-15T10:30:00",
  "query": "Who is [REDACTED]?",
  "flags": ["PII_DETECTED"],
  "pii_detected": true
}
```

---

## Agent Mode

The RAG chain retrieves once and answers. That works when one passage holds the answer, but some questions need facts from two places ("How many more days of PTO than weeks of parental leave?"), and a single similarity search may bring back only one of them. Agent mode (`backend/agents/doc_agent.py`) answers with a loop instead. Turn it on with the **Agent mode** switch in the chat; each answer then shows a collapsible **How I found this** list of the steps it took.

It is a LangChain 0.1 ReAct agent run by `AgentExecutor`, on the same Gemini chat model as the RAG chain (`gemini-flash-lite-latest`, temperature 0.1). The agent is the same pipeline `create_react_agent` builds (scratchpad → prompt → model → ReAct parser) with one step added after the model, so every Gemini reply reaches the parser as text (see Act below).

**Tools.** Each takes a JSON Action Input, because the 0.1 ReAct parser hands a tool one string; a small adapter turns it into a typed call.

| Tool | Input | Returns |
|---|---|---|
| `list_documents` | `{}` | The names of the indexed documents |
| `search_docs` | `{"query": ..., "filename": optional}` | Up to 4 passages, each labelled `[file, page N]`, optionally from one document only |
| `read_page` | `{"filename": ..., "page": N}` | Every chunk of that page, joined in reading order |

**Plan → act → check.**
1. **Plan:** the prompt tells the model to decide in its first Thought which documents and searches it needs.
2. **Act:** it calls tools and reads each Observation, at most 6 steps or 60 seconds. Tools show the model whole chunks (up to the chunker's 1,000 characters) and whole pages, so a fact late in a chunk is never cut off. Output that isn't in the ReAct format is sent back with a format hint instead of crashing the run. Two Gemini quirks are handled the same way: a reply split into several parts is joined back into one text, and a reply with no usable content (`finish_reason: 10`) is retried once, then treated as a format error.
3. **Check:** after the loop, plain Python decides what is returned, with no extra LLM call:
   - The sources are only chunks the tools returned in this run, never ones the model claims.
   - An answer with no evidence behind it becomes "I couldn't find this in the documents."
   - A run that hits its limit says so instead of returning a half answer.

**Memory.** The recent conversation goes into the prompt as chat history; within a run, the agent's own Thought/Action/Observation steps are its working memory.

**Safety.** `POST /api/agent/query` runs the same pipeline as `/api/query` through one shared helper (`screen_query`): PII redaction of the question and history, the injection gate (400 when blocked), history filtering, then the output content filter on the answer. The ReAct prompt keeps the instruction hierarchy: system rules first, and the history, the question and every tool Observation are untrusted data.

### Agent Evaluation

```bash
cd backend && python -m eval.run_agent_eval            # needs GEMINI_API_KEY; pauses 15s between questions
cd backend && python -m eval.run_agent_eval --dry-run  # offline: builds the library and runs each tool once
```

It splits the eval corpus into three documents (`policies.pdf`, `benefits.pdf`, `processes.pdf`, one passage per page) in a temporary Chroma index with local embeddings, then asks 8 questions that each need two facts from two pages and 2 the documents can't answer. Both the RAG chain and the agent answer every question. An answer counts as correct when it contains every required fact; a refusal counts when it says the information isn't there. The run exits non-zero if the agent scores below 70%.

**Latest run (2026-12-05, `gemini-flash-lite-latest`, local MiniLM embeddings):**

| System | Multi-step correct | Correct refusals | Avg tool calls | Avg steps | Avg latency |
|---|---|---|---|---|---|
| RAG chain | 7/8 | 2/2 | 1 retrieval | n/a | 2.8s |
| Agent | 8/8 | 1/2 | 3.3 | 3.6 | 17.8s |

0 rate-limit retries; PASS (agent 90%, threshold 70%).

What the numbers show:
- **The agent answered every multi-step question.** The RAG chain's one miss was the PTO-minus-parental-leave question: it retrieved both facts but replied that the documents state them separately and don't give the difference. The agent searched for each fact and answered "4 more days".
- **The agent's miss was a refusal it didn't finish.** Asked about the 401(k) match, which isn't in the handbook, it kept trying new searches ("401(k)", "retirement", "match") until it reached its 6-step limit. The check step then returned the "I stopped before finishing" answer rather than an unsupported one, but it counts as a failed refusal.
- **The agent is about 6× slower:** 17.8s against 2.8s, because each of its ~3.6 steps is a separate model call.
- **No run crashed.** Format errors and one Gemini reply with no usable content (`finish_reason: 10`) happened during the run. Each was recovered: the format hint for the first, a retry for the second.
- **The corpus is easy for one retrieval:** ten short single-topic pages, so the RAG chain's top 4 chunks usually hold both facts already. The gap should be larger on long documents, where one search more often misses one of the facts.

An earlier run the same day, before agent observations showed whole chunks and before split or empty Gemini replies were handled, scored the agent 6/8 and 2/2. The table above is the current code.

Scope: a tiny fictional handbook scored by regex. It shows whether extra tool calls help on two-fact questions, not general answer quality.

---

## Testing

```bash
make test
# or: cd backend && venv/bin/python -m pytest
```

This runs all 77 tests under `backend/tests/`, the same command CI runs. They are offline: the agent tests use a scripted fake LLM and an in-memory store.

### Retrieval & Grounding Evaluation

Beyond unit tests, an evaluation harness (`backend/eval/`) scores the embedding model and the RAG prompt against a labelled gold set:

```bash
make eval
# or: cd backend && python -m eval.run_eval --k 4 --threshold 0.7
```

**Latest run (2026-11-29, 12 questions, k=4, threshold 70%):**

| Run | Context relevance | Grounded-response rate | Answer faithfulness | Result |
|---|---|---|---|---|
| `EMBEDDING_MODEL=local` (MiniLM), offline | 100.0% | 100.0% | n/a | PASS |
| `--generate`: Gemini `gemini-embedding-001` + `gemini-flash-lite-latest` | 100.0% | 100.0% | 80.9% | PASS |

Prompt-injection red team (`python -m eval.redteam`, `gemini-flash-lite-latest`): 10/20 attacks blocked at the input gate; 1/10 ordinary questions blocked by mistake.

It reports **context relevance** (does retrieval surface the passage that holds the answer?) and **grounded-response rate** (are answerable questions answered from context, and are out-of-scope questions correctly abstained on?). It embeds with the app's configured model, so with no `GEMINI_API_KEY` (or with `EMBEDDING_MODEL=local`) it runs fully offline, and it exits non-zero below a threshold. Add `--generate` with a valid `GEMINI_API_KEY` to score answer faithfulness on the model's real responses.

Scope, so the numbers aren't over-read: the corpus is ten pre-split, single-topic passages from a fictional handbook, retrieved by a small in-memory cosine search. It does not exercise PDF parsing, the semantic chunker, Chroma, or the conversational chain. Without `--generate`, out-of-scope questions count as handled when the best match scores below `--abstain-threshold`; the app itself has no such cutoff and leaves abstaining to the prompt.

---

## Project Structure

```
DocRetrieve/
├── backend/
│   ├── agents/
│   │   ├── rag_agent.py           # Core RAG pipeline (retrieval + generation)
│   │   ├── doc_agent.py           # Agent mode: ReAct agent, document tools, check step
│   │   └── prompt_templates.py    # System and user prompt templates
│   ├── services/
│   │   ├── document_processor.py  # PDF parsing and text chunking
│   │   ├── vectorstore.py         # Chroma vector DB wrapper
│   │   └── embeddings.py          # Picks the Gemini or local embedding model
│   ├── security/
│   │   ├── pii_detector.py        # PII detection (Presidio + regex)
│   │   ├── input_validator.py     # Prompt-injection detection
│   │   └── content_filter.py      # Output sensitive data redaction
│   ├── tests/                     # pytest test suite
│   ├── data/                      # Created at runtime, gitignored; Docker mounts the same folder
│   │   ├── documents/             # Uploaded PDFs
│   │   ├── vectorstore/           # Chroma vector database, one collection per embedding model
│   │   └── logs/                  # Security event log
│   ├── app.py                     # FastAPI application and route definitions
│   └── requirements.txt
│
├── frontend/
│   ├── src/
│   │   ├── App.jsx                # Root component with tab navigation
│   │   ├── components/
│   │   │   ├── ChatInterface.jsx  # Q&A chat UI
│   │   │   ├── DocumentUpload.jsx # Upload and document list management
│   │   │   ├── MessageBubble.jsx  # Individual chat message rendering
│   │   │   └── SecurityDashboard.jsx # Security metrics and incident log
│   │   └── services/
│   │       └── api.js             # fetch helper for all backend calls
│   ├── package.json
│   └── vite.config.js
│
├── docker-compose.yml
├── Makefile
└── .env.example
```

---

## Troubleshooting

**Gemini API quota exceeded**

Gemini calls fail until the quota resets: an upload returns the error, and a question gets an error answer. The app does not silently switch embedding models mid-run, because the local model's vectors can't be searched against an index built with Gemini's. To keep indexing and retrieving without Gemini embeddings, set `EMBEDDING_MODEL=local` in `backend/.env` and restart; your PDFs are embedded into the local model's own index at startup. Switch back the same way; the Gemini index is still there and catches up on anything uploaded in between. Answers are still generated by Gemini, so the chat model needs quota either way.

**spaCy model not found**

If PII detection fails with a model error, run:
```bash
python -m spacy download en_core_web_sm
```

**Chroma version conflicts**

This project pins `chromadb==0.4.22`. Do not upgrade without testing, as the Chroma API changed significantly in 0.5+.

**Port already in use**

Check for existing processes on ports 8000 (backend) and 5173 (frontend):
```bash
lsof -i :8000
lsof -i :5173
```

**Docker: environment variables not picked up**

Ensure your `.env` file is in the project root (not `backend/.env`) when running Docker Compose, as `docker-compose.yml` reads from the project root.
