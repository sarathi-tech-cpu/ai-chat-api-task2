# AI Chat API (Task 2: Tests, README & Demo)

A FastAPI-based AI chat backend with PostgreSQL persistence, session isolation, per-key rate limiting, token/cost tracking, and streaming Gemini responses via the OpenAI-compatible API.

## Architecture
- **FastAPI (`app/main.py`)**: REST API with `x-api-key` authentication, CORS, and `StreamingResponse` for token-by-token replies.
- **SQLAlchemy + PostgreSQL**: Stores `sessions`, `messages`, and `rate_limit_logs` tables.
- **LLM Integration**: Uses Gemini (`gemini-3.6-flash`) through the OpenAI-compatible endpoint with a sliding token window (`MAX_WINDOW_TOKENS`).
- **Tests (`tests/test_app.py`)**: Covers authentication, session isolation, rate limiting (`429`), 404 handling, and mocked streaming replies.

## Setup
1. Install dependencies:
   ```powershell
   pip install fastapi uvicorn sqlalchemy psycopg2-binary python-dotenv openai pytest pytest-cov httpx
## Test Coverage
- 7 passed, **89% coverage**
