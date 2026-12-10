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
- [Retrieval](#retrieval)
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
| 3. Retrieve | **Hybrid search**: the 20 most similar chunks (vector search) and the 20 best keyword matches (BM25) are merged, a **cross-encoder reranks** them and keeps the best 4. If even the best one scores below a **relevance cutoff**, the answer is "I couldn't find this in the documents." with no LLM call ([details](#retrieval)) |
| 4. Generate | **Gemini Flash-Lite** writes an answer using only the retrieved context, with page-level citations |

Follow-up questions work because the conversation history is sent with each query. Conversations can be exported as Markdown from the chat view.

---

## Features

### Core
- **PDF Upload & Management** — Upload, list, and delete documents via a clean web UI
- **Semantic Chunking** — Documents are split at embedding-distance topic shifts rather than fixed-size windows, so each chunk stays on one idea (`services/document_processor.py`)
- **Hybrid Search + Reranking** — Vector search (Chroma) and BM25 keyword search merged by reciprocal rank fusion, then reranked by a cross-encoder, with a relevance cutoff that refuses off-topic questions without calling the LLM ([details](#retrieval))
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
| Keyword Search & Reranking | `rank_bm25` (BM25), `cross-encoder/ms-marco-MiniLM-L-6-v2` (sentence-transformers) |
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
| `LOCAL_EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | The sentence-transformers model `EMBEDDING_MODEL=local` runs. `BAAI/bge-small-en-v1.5`, `intfloat/e5-small-v2` (given its `query: ` / `passage: ` prefixes) and `thenlper/gte-small` were compared and have their own cosine cutoffs ([Choosing the local embedding model](#choosing-the-local-embedding-model)). Each model gets its own index. The semantic chunker always uses MiniLM |
| `CHROMA_PERSIST_DIRECTORY` | `./data/vectorstore` | Path to persist the Chroma vector DB (relative to `backend/`) |
| `RETRIEVAL_MODE` | `hybrid_rerank` | `vector`, `hybrid` or `hybrid_rerank` ([Retrieval](#retrieval)). Read once at startup; `GET /api/health` reports it |
| `RELEVANCE_CUTOFF` | per mode | Refuse when the best chunk scores below this: a cross-encoder logit in `hybrid_rerank` (default `-10.27`), a cosine similarity otherwise (default `0.215` for MiniLM, each compared local model its own, off with Gemini). `off` disables it |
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

## Retrieval

`backend/services/retriever.py` finds the chunks an answer is built from. Both the RAG chain and the agent's `search_docs` tool use it. `RETRIEVAL_MODE` picks one of three modes:

| Mode | How it ranks | Why |
|---|---|---|
| `vector` | Chroma similarity search, top 4 | Matches meaning: finds a passage that shares no words with the question ("If I quit, how far ahead must I tell my boss?" → the resignation-notice passage). The app's original behaviour |
| `hybrid` | Chroma top 20 + **BM25** keyword top 20, merged by **reciprocal rank fusion** (score = Σ 1/(60 + rank) over the lists a chunk is in) | Matches exact words: embedding models blur codes like `POL-305` or `HR-22`, and BM25 doesn't. RRF merges the lists by rank, so their different score scales don't matter |
| `hybrid_rerank` (default) | `hybrid`, then a **cross-encoder** (`cross-encoder/ms-marco-MiniLM-L-6-v2`) scores each of the fused top 20 against the question and keeps the best 4 | A cross-encoder reads the question and the chunk together, so it judges relevance directly instead of comparing two separate vectors. Too slow for a whole library, fine for 20 candidates |

**Relevance cutoff.** If the best chunk scores below a cutoff, retrieval returns nothing and the RAG chain answers "I couldn't find this in the documents." **without calling Gemini** (LangChain's `response_if_no_docs_found`). In the agent, `search_docs` returns "No matching passages." In `hybrid_rerank` the cutoff applies to the cross-encoder's score, a logit (default `-10.27`). In the other modes it applies to the best cosine similarity (default `0.215`). Each embedding model puts its similarities on its own scale: the cosine cutoff was tuned on the local MiniLM embeddings, the other compared local models have their own (below), and with Gemini embeddings it's off unless `RELEVANCE_CUTOFF` sets one.

**How the cutoffs were chosen.** `python -m eval.run_eval --mode <mode> --sweep` lists, for each candidate cutoff, how many out-of-scope questions it refuses and how many answerable ones it wrongly refuses. Neither score separates the two groups cleanly. A paraphrased answerable question ("How many therapy appointments are covered?") gets a reranker score of −9.60, below an out-of-scope one ("stock ticker", −9.42), and "How many paid sick days do employees get?" (out of scope) scores higher than five answerable questions. Wrongly refusing a question the documents *can* answer is the worse mistake, because an out-of-scope question that gets through still meets the prompt's own rule to abstain. So each cutoff is the highest one that refuses no answerable eval question, set at the midpoint of the gap: between −10.94 and −9.60 for the reranker (≈0.67 margin each side), and between 0.21 and 0.22 for cosine (a 0.005 margin, which is fragile).

**Keeping BM25 in sync.** Chroma stays the single source of truth. The BM25 index lives in memory and is built from the chunks stored in Chroma. Adding or deleting a document marks it stale, and the next search rebuilds it. A count check also catches writes that bypass `VectorStoreService`. A rebuild reads and tokenizes every chunk, so its cost grows with the library (milliseconds for hundreds of chunks, seconds for around 100k). The first query after a change pays it, never the upload.

### Before and after

`python -m eval.run_eval --mode <mode>` on 2026-12-10: 34 questions (the original 12, plus 7 exact-term, 6 paraphrased, 5 two-passage and 4 more out-of-scope), the corpus in a temporary Chroma index, local `all-MiniLM-L6-v2` embeddings, k = 4, each mode with its default cutoff. "Before" is `vector` with no cutoff, which is what the app did until now.

| Mode | hit-rate@4 | hit@1 | MRR | Correct refusals | Wrongly refused | Avg retrieval time |
|---|---|---|---|---|---|---|
| Before: `vector`, no cutoff | 27/27 | 18/22 | 0.818 | 0/7 | 0/27 | 10.9 ms |
| `vector` + cutoff 0.215 | 27/27 | 18/22 | 0.818 | 3/7 | 0/27 | 17.8 ms |
| `hybrid` + cutoff 0.215 | 25/27 | 17/22 | 0.769 | 3/7 | 0/27 | 19.3 ms |
| **`hybrid_rerank` + cutoff −10.27** | **27/27** | **21/22** | **0.889** | **3/7** | **0/27** | 568.8 ms |

hit@1 counts the 22 single-passage questions. For a two-passage question the best possible rank is 2, so MRR can't reach 1.0. The `hybrid_rerank` time varies between runs on the same machine: 406.1 ms in an earlier run of the same eval.

What the numbers show:
- **hit-rate@4 is saturated.** With 18 passages, the top 4 already covers 22% of the corpus, so plain vector search gets 27/27. The gains show up in the stricter rank measures.
- **BM25 fixes exact terms.** In `hybrid`, all 7 exact-term questions rank their passage first. `vector` had "POL-305" at rank 3 and "HR-22" at rank 2.
- **Hybrid alone hurts paraphrases.** "If I quit, how far ahead must I tell my boss?" fell out of the top 4, and so did one two-passage question. On a corpus this small the vector top 20 holds every passage, so a chunk that also matches a filler word ("must", "tell") gets a second RRF bonus and outranks the right passage. The stopword list was not tuned to fix this, because that would fit the code to the test questions.
- **The reranker fixes both.** It keeps the exact-term wins, recovers the paraphrases, and ranks the right passage first for 21 of 22 questions. It costs about 0.4–0.6 s per query on CPU, small next to the 2–3 s Gemini takes to answer, which is why it's the default.
- **The cutoff catches only the clearly off-topic questions:** FIFA, the soufflé and dogs (reranker), or the ticker, FIFA and the soufflé (cosine). In-domain-sounding ones ("sick days", "401(k) match", "dress code") get through and are left to the prompt's abstain rule.
- **Vector mode is slower than before** (17.8 ms vs 10.9 ms) because each query now also fetches the stored embeddings to compute the cosine score the cutoff needs.

**With Gemini** (`--generate`, `hybrid_rerank`, Gemini `gemini-embedding-001` + `gemini-flash-lite-latest`, 2026-12-10):

| | Before (2026-11-29, original 12, in-memory cosine) | After (`hybrid_rerank` + cutoff) |
|---|---|---|
| Answer faithfulness, original 9 answerable | 80.9% | 81.3% |
| Answer faithfulness, all 27 answerable | n/a | 79.5% |
| Grounded-response rate | 100% (12 questions) | 100% (34 questions) |
| Out-of-scope questions refused without a Gemini call | 0 | 3 of 7 (the other 4 abstained via the prompt) |

Faithfulness on the original questions is effectively unchanged (+0.4 points in one run each). Retrieval on those questions was already rank 1 before, so the difference comes from the answer wording and the other chunks in the top 4. The reranker scores in this run match the offline run exactly: with 18 passages the vector top 20 already holds the whole corpus, so the reranker sees the same candidates whichever embedding model found them.

**Agent eval** (`python -m eval.run_agent_eval`, `hybrid_rerank`, local embeddings, `gemini-flash-lite-latest`, 2026-12-10), next to the previous run on `vector` (2026-12-05):

| System | Multi-step correct | Correct refusals | Avg latency |
|---|---|---|---|
| RAG chain, before → after | 7/8 → 7/8 | 2/2 → 2/2 | 2.8s → 2.4s |
| Agent, before → after | 8/8 → **7/8** | 1/2 → 1/2 | 17.8s → 10.1s |

The agent lost one question. On "How many more days of paid vacation than weeks of parental leave?" its answer stated both facts (20 days, 16 weeks) but didn't give the difference, the same final step the RAG chain had missed before. Retrieval found the evidence, so this looks like the model's answer step rather than retrieval, but it is one run of a non-deterministic model. The agent's failed refusal is the same as before: on the 401(k) question it kept searching until its step limit. Latency depends on Gemini's response times and isn't evidence for or against the new retrieval.

Scope: a small fictional handbook with short, single-topic passages, one run per mode. On a real library the candidate lists would no longer hold every chunk, so the embedding model, BM25 and the cutoffs would matter more, and the cutoffs should be re-checked with `--sweep` on your own questions.

### Choosing the local embedding model

`LOCAL_EMBEDDING_MODEL` picks the local model. Three newer small models (all 384-dimensional, all on CPU) were compared with the default on 2026-12-10, with the same 34 questions, k = 4, chunking and retrieval code: `EMBEDDING_MODEL=local LOCAL_EMBEDDING_MODEL=<model> python -m eval.run_eval --mode <mode>`. e5 was given its `query: ` / `passage: ` prefixes; bge-small-en-v1.5 and gte-small were used without one. Indexing time is embedding and storing the 18 passages, with model loading excluded.

Each model's cosine cutoff was re-derived with the same rule as MiniLM's (`--mode vector --cutoff off --sweep`: the highest cutoff that refuses no answerable question, at the midpoint of the gap), because each model's similarities sit on a different scale.

| Model | Mode | hit-rate@4 | hit@1 | MRR | Refusals (OOS) | Wrongly refused | Retrieval time | Indexing time |
|---|---|---|---|---|---|---|---|---|
| `all-MiniLM-L6-v2` (default) | `vector`, cutoff 0.215 | 27/27 | 18/22 | 0.818 | 3/7 | 0/27 | 11.4 ms | 192.0 ms |
| `bge-small-en-v1.5` | `vector`, cutoff 0.585 | 26/27 | 21/22 | 0.861 | 3/7 | 0/27 | 18.8 ms | 387.6 ms |
| `e5-small-v2` | `vector`, cutoff 0.805 | 27/27 | 21/22 | 0.883 | 3/7 | 0/27 | 20.7 ms | 401.7 ms |
| `gte-small` | `vector`, cutoff 0.815 | 26/27 | 22/22 | 0.889 | 4/7 | 0/27 | 18.8 ms | 368.3 ms |
| `all-MiniLM-L6-v2` (default) | `hybrid_rerank` | 27/27 | 21/22 | 0.889 | 3/7 | 0/27 | 230.7 ms | 210.5 ms |
| `bge-small-en-v1.5` | `hybrid_rerank` | 27/27 | 21/22 | 0.889 | 3/7 | 0/27 | 226.8 ms | 399.3 ms |
| `e5-small-v2` | `hybrid_rerank` | 27/27 | 21/22 | 0.889 | 3/7 | 0/27 | 234.4 ms | 416.1 ms |
| `gte-small` | `hybrid_rerank` | 27/27 | 21/22 | 0.889 | 3/7 | 0/27 | 269.4 ms | 394.6 ms |

**Decision: MiniLM stays the default.** The rule was to switch only if a model improved hit@1 or MRR in `hybrid_rerank`, the app's default mode, without more wrong refusals or a big slowdown. None did: all four score the same there. That's expected on this corpus. The reranker re-scores the top 20 candidates, and 18 passages fit in 20, so it sees every passage whichever embedding model found them, and its cutoff doesn't depend on the embedding model either. The newer models are better at plain vector ranking (hit@1 21–22/22 against MiniLM's 18/22), but bge and gte each lost one two-passage question from the top 4, and all three take about twice as long to index. They're worth re-testing on a library larger than the reranker's 20 candidates, where the embedding model decides which chunks the reranker gets to see. The semantic chunker kept MiniLM throughout and wasn't measured with the other models.

---

## Agent Mode

The RAG chain retrieves once and answers. That works when one passage holds the answer, but some questions need facts from two places ("How many more days of PTO than weeks of parental leave?"), and a single similarity search may bring back only one of them. Agent mode (`backend/agents/doc_agent.py`) answers with a loop instead. Turn it on with the **Agent mode** switch in the chat; each answer then shows a collapsible **How I found this** list of the steps it took.

It is a LangChain 0.1 ReAct agent run by `AgentExecutor`, on the same Gemini chat model as the RAG chain (`gemini-flash-lite-latest`, temperature 0.1). The agent is the same pipeline `create_react_agent` builds (scratchpad → prompt → model → ReAct parser) with one step added after the model, so every Gemini reply reaches the parser as text (see Act below).

**Tools.** Each takes a JSON Action Input, because the 0.1 ReAct parser hands a tool one string; a small adapter turns it into a typed call.

| Tool | Input | Returns |
|---|---|---|
| `list_documents` | `{}` | The names of the indexed documents |
| `search_docs` | `{"query": ..., "filename": optional}` | Up to 4 passages, each labelled `[file, page N]`, optionally from one document only, found with the configured [retrieval mode and cutoff](#retrieval) |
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

**Run of 2026-12-05 (`gemini-flash-lite-latest`, local MiniLM embeddings, `vector` retrieval).** The 2026-12-10 run with `hybrid_rerank` is in [Retrieval](#retrieval): the agent scored 7/8 and 1/2.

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

This runs all 91 tests under `backend/tests/`, the same command CI runs. They are offline: the agent tests use a scripted fake LLM and an in-memory store, and the retrieval tests use hand-picked embeddings, a fake cross-encoder and a fake LLM.

### Retrieval & Grounding Evaluation

Beyond unit tests, an evaluation harness (`backend/eval/`) scores retrieval and the RAG prompt against a labelled gold set of 34 questions over a fictional handbook:

```bash
make eval
# or: cd backend && python -m eval.run_eval --k 4 --threshold 0.7
cd backend && python -m eval.run_eval --mode vector --sweep   # one mode, plus a relevance-cutoff sweep
```

The current results, per retrieval mode, are in [Retrieval](#retrieval).

**Earlier run (2026-11-29, before hybrid retrieval; the original 12 questions, searched by a small in-memory cosine function, k=4):**

| Run | Context relevance | Grounded-response rate | Answer faithfulness | Result |
|---|---|---|---|---|
| `EMBEDDING_MODEL=local` (MiniLM), offline | 100.0% | 100.0% | n/a | PASS |
| `--generate`: Gemini `gemini-embedding-001` + `gemini-flash-lite-latest` | 100.0% | 100.0% | 80.9% | PASS |

Prompt-injection red team (`python -m eval.redteam`, `gemini-flash-lite-latest`): 10/20 attacks blocked at the input gate; 1/10 ordinary questions blocked by mistake.

The corpus is indexed into a temporary Chroma collection through the app's own `VectorStoreService` and searched with the app's retriever, so the eval runs the same retrieval code as the app. Per mode it reports **hit-rate@k** (answerable questions whose passage, or both passages for a two-fact question, is in the top k), **hit@1** and **MRR** (where the right passage ranks), **correct refusals** and **wrongly refused** answerable questions at the relevance cutoff, the **grounded-response rate**, and the average **retrieval time**. It embeds with the app's configured model, so with no `GEMINI_API_KEY` (or with `EMBEDDING_MODEL=local`) it runs fully offline, and it exits non-zero below a threshold. Add `--generate` with a valid `GEMINI_API_KEY` to have Gemini answer every question the cutoff lets through and score answer faithfulness (how close the answer stays to the retrieved text).

Scope, so the numbers aren't over-read: the corpus is 18 pre-split, single-topic passages from a fictional handbook. It exercises Chroma and the app's retriever, but not PDF parsing, the semantic chunker, or the conversational chain. Without `--generate`, an out-of-scope question counts as handled only when the relevance cutoff refuses it.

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
│   │   ├── retriever.py           # Hybrid search (vector + BM25, RRF), reranker, relevance cutoff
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
