# Helpdesk Tickets App

Helpdesk ticket management API built with Python, FastAPI, LangChain, and LangGraph following Hexagonal Architecture (Ports and Adapters).

## Tech Stack

- **Python**: 3.12+
- **API Framework**: FastAPI + Uvicorn
- **Configuration**: Pydantic Settings
- **AI Orchestration**: LangChain, LangChain Core, LangChain OpenAI, LangChain Chroma, LangGraph
- **Vector Store**: ChromaDB
- **Testing & Quality**: pytest, httpx, Ruff
- **Containerization**: Docker & Docker Compose (development setup)

## Project Structure

```text
.
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
├── requirements.txt
├── requirements-dev.txt
├── .env.example
├── src/
│   └── helpdesk/
│       ├── config.py
│       ├── main.py
│       ├── domain/
│       │   └── ticket.py
│       ├── application/
│       │   ├── ports.py
│       │   └── ticket_service.py
│       └── adapters/
│           ├── inbound/
│           │   └── http/
│           │       ├── health.py
│           │       └── tickets.py
│           └── outbound/
│               ├── graph/
│               │   ├── graph_ticket_workflow.py
│               │   ├── helpdesk_graph_service.py
│               │   ├── prompts.py
│               │   └── schemas.py
│               └── vectorstore/
│                   ├── chroma_setup.py
│                   ├── confidence_calculator.py
│                   ├── prompts.py
│                   ├── schemas.py
│                   └── vector_rag_service.py
└── tests/
    └── adapters/
        ├── inbound/
        │   └── http/
        │       └── test_health.py
        └── outbound/
            ├── graph/
            │   └── test_helpdesk_graph_service.py
            └── vectorstore/
                ├── test_confidence_calculator.py
                └── test_vector_rag_service.py
```

## Tickets API

The `ticket_id` (e.g. `TK-A1B2C3`) is used as the LangGraph `thread_id`; the SQLite checkpointer (`CHECKPOINT_DB_PATH`) persists ticket state between requests, so no sessions or extra database are needed.

| Method | Path | Description |
|---|---|---|
| POST | `/tickets` | Body `{"query": "..."}`. Returns `201` with the ticket: `resolved` (automatic answer) or `pending_human` |
| GET | `/tickets/{ticket_id}` | Ticket status and `final_answer` once available (poll this) |
| GET | `/tickets/pending` | Tickets awaiting a human agent (includes `rag_answer` as context) |
| POST | `/tickets/{ticket_id}/human-answer` | Body `{"answer": "..."}`. Resumes the workflow; `404` unknown ticket, `409` not pending |

Flow: `POST /tickets` → if `pending_human`, an agent calls `GET /tickets/pending` and `POST /tickets/{id}/human-answer` → the user polls `GET /tickets/{id}` until `status` is `resolved`.

Note: the workflow service is built on first ticket request, so `OPENAI_API_KEY` and the ChromaDB index are required for `/tickets` endpoints.

## Configuration

Copy the environment template before running locally:

```bash
cp .env.example .env
```

Update `.env` with your local values (for example, `OPENAI_API_KEY` once LLM features are enabled). Never commit `.env` to version control.

## Running with Docker Compose

Build the development image:

```bash
docker compose build
```

Start the API with hot-reload on `http://localhost:8000`:

```bash
docker compose up
```

Interactive OpenAPI documentation is available at `http://localhost:8000/docs`, and the health endpoint is at `GET /health`.

## Vector Store Setup (ChromaDB)

Index the Markdown knowledge base in `docs/` into ChromaDB (one-time setup):

```bash
docker compose run --rm api python -m helpdesk.adapters.outbound.vectorstore.chroma_setup
```

Force rebuilding the persisted ChromaDB database from scratch:

```bash
docker compose run --rm api python -m helpdesk.adapters.outbound.vectorstore.chroma_setup --force
```

## Testing & Linting

Verify that core dependencies import properly:

```bash
docker compose run --rm api python -c "import fastapi, uvicorn, pydantic_settings, langchain, langchain_core, langchain_openai, langgraph, pytest; print('All packages imported successfully')"
```

Run the test suite:

```bash
docker compose run --rm api pytest -v
```

Run linting and formatting checks with Ruff:

```bash
docker compose run --rm api ruff check src tests
```
