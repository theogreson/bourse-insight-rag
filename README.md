# Intelligence Hub — Hybrid RAG Assistant for the Casablanca Stock Exchange

![Python](https://img.shields.io/badge/python-3.11-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688)
![LangGraph](https://img.shields.io/badge/LangGraph-0.2-purple)
![Qdrant](https://img.shields.io/badge/Qdrant-vector%20DB-dc244c)
![Neo4j](https://img.shields.io/badge/Neo4j-knowledge%20graph-018bff)
![Tests](https://img.shields.io/badge/tests-74%20passing-brightgreen)

An internal document assistant that answers questions about financial and regulatory documents (annual reports, market statistics, investor guides) with **cited, verifiable sources**. It combines vector search, keyword search, cross-encoder re-ranking and a Neo4j knowledge graph, orchestrated with LangGraph, and answers in **French, English, Arabic or Moroccan Darija**.

<p align="center">
  <img src="docs/screenshots/chat.png" alt="Chat interface answering a question about the Casablanca Stock Exchange, with retrieved sources" width="560">
</p>

## Features

- **Hybrid retrieval**: Qdrant dense vectors + BM25 keyword search, merged and re-ranked by a cross-encoder.
- **Knowledge graph**: an LLM extracts people, departments, topics and their relations into Neo4j. Relationship questions ("who wrote…", "qui est expert en…") also query the graph.
- **Grounded answers**: the model answers only from retrieved passages. Any filename it cites that was not actually retrieved is flagged as unverifiable.
- **Multilingual**: the answer follows the question's language even though the documents are mostly French. Non-French questions are expanded into a bilingual search query.
- **Conversational memory**: follow-up questions ("and in 2018?") are rewritten from the conversation history stored in Redis.
- **Ingestion with OCR**: PDF, DOCX, XLSX and images. Tesseract OCR handles scanned pages, charts and badly encoded text.
- **Pluggable LLM**: Groq, OpenAI, Anthropic or a local Ollama model, selected with one environment variable.
- **Web app**: login with user and admin roles, streaming chat, admin dashboard (ingestion log, statistics, delete, reindex) and PDF upload.

## Architecture

![Hybrid RAG architecture](docs/rag-workflow-detailed-bourse.png)

Each question goes through a LangGraph state graph:

```text
summarize_history ─► classify ─► vector ─┬──────────────► generate ─► END
                                         └─► graph (Neo4j) ─┘
```

| Step | What it does |
|---|---|
| `summarize_history` | Rewrites a follow-up into a standalone question using the conversation history |
| `classify` | Keyword routing: relationship questions go `HYBRID` (vector + graph), everything else `VECTOR` |
| `vector` | Qdrant + BM25 candidates → cross-encoder re-ranking → top-k passages |
| `graph` | Fuzzy entity match in Neo4j, returns neighbouring relations. Non-blocking if Neo4j is down |
| `generate` | Grounded answer in the question's language, then citation verification |

More diagrams are in [`docs/`](docs/): [global architecture](docs/architecture-global.svg), [ingestion workflow](docs/workflow-ingestion.svg), [question-answering workflow](docs/workflow-question-answering.svg), [knowledge graph model](docs/knowledge-graph.svg).

## Tech stack

| Layer | Technology |
|---|---|
| API and web | FastAPI, Uvicorn, HTML/CSS/JS (no build step) |
| Orchestration | LangGraph |
| Vector store | Qdrant |
| Keyword search | `rank_bm25` |
| Embeddings | `sentence-transformers` (`paraphrase-multilingual-MiniLM-L12-v2`) |
| Re-ranking | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| Knowledge graph | Neo4j 5 |
| Memory | Redis (in-process fallback) |
| Parsing and OCR | PyMuPDF, python-docx, pandas/openpyxl, Tesseract |
| LLM providers | Groq, OpenAI, Anthropic, Ollama |
| Evaluation | Retrieval benchmark (hit@k, MRR), RAGAS |

## Quick start

### Prerequisites

- Python 3.11
- Docker (for Qdrant, Neo4j and Redis)
- An API key for one LLM provider (Groq has a free tier), or Ollama running locally
- Optional: [Tesseract OCR](https://github.com/UB-Mannheim/tesseract/wiki) with French language data, for scanned PDFs

### 1. Install

```bash
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>
python -m venv venv
# Windows: .\venv\Scripts\Activate.ps1    macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure

```bash
cp .env.example .env      # Windows: copy .env.example .env
```

Fill in at least: `CHAT_PASSWORD`, `ADMIN_PASSWORD`, `SESSION_SECRET`, `QDRANT_API_KEY`, `NEO4J_PASSWORD` and your LLM key (for example `GROQ_API_KEY`). Generate a session secret with:

```bash
python -c "import secrets; print(secrets.token_urlsafe(48))"
```

### 3. Start the databases

```bash
docker compose up -d qdrant neo4j redis
```

### 4. Add documents and index them

Put your PDF, DOCX, XLSX or image files in `data/documents/` (the folder is empty in this repository, see [Data](#data)), then run:

```bash
python -m app.ingestion.ingest              # index everything
python -m app.ingestion.ingest --only-new   # only documents not yet in Qdrant
python -m app.ingestion.ingest --skip-graph # vectors only, no Neo4j extraction
```

### 5. Run the app

```bash
python -m uvicorn app.main:app --reload
```

Open <http://localhost:8000> and log in with the credentials from `.env`.

### Full Docker alternative

```bash
docker compose up -d --build
docker compose exec app python -m app.ingestion.ingest
```

The app container reads `.env` and reaches the databases by service name. With `LLM_PROVIDER=ollama`, Ollama is expected on the host machine.

## Usage

| Page / endpoint | Access | Description |
|---|---|---|
| `/login` | Public | Login page |
| `/chat` | User, admin | Chat assistant |
| `/dashboard` | Admin | Ingestion log, statistics, delete, reindex |
| `/admin/upload-ui` | Admin | Upload a PDF (queued for background ingestion) |
| `/docs` | Public | Swagger / OpenAPI |
| `GET /health` | Public | Status of Qdrant, Redis and Neo4j |
| `POST /ask` | User, admin | Ask a question (JSON) |
| `POST /ask/stream` | User, admin | Same, streamed as Server-Sent Events |
| `POST /summarize` | User, admin | Summary of one indexed document |
| `GET /admin/documents`, `GET /admin/stats` | Admin | Ingestion log and statistics |
| `POST /admin/upload`, `POST /admin/reindex` | Admin | Upload a PDF, rebuild the index |
| `DELETE /admin/documents/{name}` | Admin | Remove a document from Qdrant, Neo4j and the log |

API routes also accept HTTP Basic credentials:

```bash
curl -u user:<password> -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What was the market capitalization in 2024?", "top_k": 5}'
```

The response contains `answer`, `sources` (text, document, page, score, `cited` flag), `route`, `thread_id` and `unverifiable_citations`. Send the same `thread_id` again to ask a follow-up.

## Configuration

All settings are environment variables, read from `.env` (see [`.env.example`](.env.example) for the full list).

| Variable | Purpose | Default |
|---|---|---|
| `APP_ENV` | `production` enforces credentials and secure cookies | `development` |
| `LLM_PROVIDER` | `groq`, `openai`, `anthropic` or `ollama` | `groq` |
| `EMBEDDING_MODEL` | Sentence-transformers model | `paraphrase-multilingual-MiniLM-L12-v2` |
| `CHUNK_SIZE`, `CHUNK_OVERLAP` | Chunking, in words | `800`, `100` |
| `QDRANT_*` | Vector database connection | `localhost:6333` |
| `NEO4J_*` | Knowledge graph connection | `bolt://localhost:7687` |
| `REDIS_URL`, `MEMORY_TTL_SECONDS` | Conversation memory | 30 days |
| `MAX_UPLOAD_SIZE_BYTES` | Upload limit | 25 MB |

Changing `EMBEDDING_MODEL` or `CHUNK_SIZE` requires a reindex:

```bash
python -m app.ingestion.reset_index && python -m app.ingestion.ingest
```

## Project structure

```text
app/
  main.py               FastAPI app, HTML pages, login/logout
  auth.py               Signed cookie sessions, user/admin roles
  config.py             Settings (pydantic-settings)
  api/                  Employee API (routes.py) and admin API (admin.py)
  orchestration/        LangGraph pipeline
  retrieval/            Qdrant, BM25, hybrid retrieval and re-ranking
  ingestion/            Parsing, OCR, chunking, embeddings, batch ingestion
  graph/                Neo4j client, entity extraction, graph queries
  llm/                  Provider clients, prompts, citations, memory
  evaluation/           Retrieval benchmark and RAGAS runner
  static/               Login, chat, dashboard and upload pages
data/
  documents/            Your source documents (not included)
  evaluation/           Gold questions and benchmark results
docs/                   Architecture diagrams and screenshots
tests/                  Unit tests (pytest)
```

## Testing and evaluation

```bash
python -m pytest -q
```

The 74 tests cover chunking, parsing, vector store IDs, LangGraph routing, LLM client behaviour, citation verification, graph extraction and query matching, and security hardening (forged cookies, upload validation).

**Retrieval benchmark.** [`data/evaluation/gold_questions.jsonl`](data/evaluation/gold_questions.jsonl) holds 5 annotated questions (4 answerable, 1 that must be refused). The benchmark is a provider-independent BM25 baseline over native PDF text:

```bash
python -m app.evaluation.retrieval_eval data/evaluation/gold_questions.jsonl --top-k 5
```

| Metric | Baseline (27 documents, 598 chunks) |
|---|---|
| Document hit@1 / hit@5 | 50% / 50% |
| Page hit@5 | 25% |
| MRR | 0.50 |
| Negative case correctly unmatched | 100% |

This is a floor for the keyword component only, not the full hybrid pipeline.

**RAGAS.** `python -m app.evaluation.ragas_eval dataset.jsonl` computes faithfulness, answer relevancy and context precision on a JSONL file with `question`, `answer`, `contexts` and `ground_truth`. It needs an evaluator LLM key.

## Data

The source documents are not included in this repository. The development corpus was 27 public reports of the Casablanca Stock Exchange, the AMMC and listed companies. Add your own files to `data/documents/` before ingesting. The evaluation gold set refers to documents from that corpus.

## Limitations and roadmap

- Authentication uses two shared accounts (user and admin), not SSO or per-department permissions.
- Streaming chunks the finished answer; it is not native token streaming from the provider.
- Ingestion runs as an in-process background task with no persistent job queue or progress API, and locks do not coordinate across several app replicas.
- The re-ranker is English-trained while the corpus is French; a multilingual re-ranker would likely improve ranking.
- The evaluation set is small (5 questions).

## Disclaimer

This project was built during an internship at the Casablanca Stock Exchange. It is not an official product of the Casablanca Stock Exchange, and its answers are not investment advice. Always check the cited sources.
