# DocChat — Multi-Agent RAG System

A document Q&A system built with **LangGraph**, using a multi-agent pipeline
(retriever → reflection → synthesis) instead of a single retrieve-and-generate
call, so it can recognize when it doesn't have enough information rather than
hallucinating an answer.

## Architecture

```
START → retriever → reflection → (conditional) → synthesis → END
                          ↑                  |
                          └── retry (max 2x) ┘  (if retrieval insufficient)
```

- **retriever** — embeds the question, pulls top-k chunks from a FAISS index
  built from the uploaded PDF (local sentence-transformer embeddings, no
  external embedding API needed).

### Table-aware ingestion (Docling)

Ingestion uses [Docling](https://github.com/docling-project/docling) (IBM's
open-source document parser) instead of a plain text loader. This matters for
documents with tables and matrices: a naive character-count splitter
(`RecursiveCharacterTextSplitter`) can cut a table in half mid-row, scattering
its cells across two unrelated chunks. Docling parses the PDF's actual layout
first, so it recognizes tables, headings, and lists as structured elements.
Its `HybridChunker` then chunks around that structure — a table stays intact
in one chunk, and each chunk gets the nearest heading attached as context —
instead of chunking blindly by character count.
- **reflection** — an LLM call that judges whether the retrieved chunks
  actually contain enough information to answer the question. This is what
  makes it "multi-agent" rather than plain RAG: retrieval quality is checked
  before generation, and the graph can loop back and retry.
- **synthesis** — generates the final answer with inline source citations,
  or gives an honest "I don't have enough information" if reflection failed
  after retries were exhausted.

## Setup

This project runs entirely locally by default — no API key, no per-token cost.
The LLM is served by [Ollama](https://ollama.com) running on your own machine.

### 1. Install Ollama and pull a model

```bash
curl -fsSL https://ollama.com/install.sh | sh   # Linux
ollama pull llama3.1
ollama serve   # starts the local Ollama server (usually auto-starts after install)
```

Leave `ollama serve` running in its own terminal (or let it run as a background
service — check `systemctl status ollama` on Ubuntu).

### 2. Install project dependencies

```bash
python -m venv venv
source venv/bin/activate  # or venv\Scripts\activate on Windows
pip install -r requirements.txt
cp .env.example .env
```

### Switching to Claude instead of Ollama

If you want Claude's response quality instead of a local model (e.g. for a
polished deployed demo), open `graph/nodes.py` and follow the comment there:
swap the `ChatOllama` import/line for the commented-out `ChatAnthropic` one,
uncomment `langchain-anthropic` in `requirements.txt`, `pip install` it, and
add your `ANTHROPIC_API_KEY` to `.env`.

## Run the backend

```bash
uvicorn main:app --reload
```

API docs available at `http://localhost:8000/docs`.

## Run the frontend (Streamlit, for quick local testing)

```bash
streamlit run streamlit_app.py
```

## Endpoints

- `POST /upload` — upload a PDF, returns a `session_id`
- `POST /chat` — send `{"session_id": ..., "question": ...}`, returns the answer + sources
- `GET /health` — health check

## Demo

[Add a screenshot or GIF here once it's running]

## Notes / limitations

- Sessions are stored in memory — restarting the server clears uploaded docs.
  Swap `SESSIONS` in `main.py` for Postgres/Redis for persistence.
- Currently PDF-only; extend `rag/ingest.py` loaders for other file types.
- Retry loop is capped at 2 attempts (`MAX_RETRIES` in `graph/nodes.py`) to
  avoid infinite loops if retrieval is genuinely insufficient.
