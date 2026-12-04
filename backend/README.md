# Backend — Chest X-Ray GenAI System

FastAPI backend following a layered architecture (`API Router → Service → Repository → Database`) with modular pre-trained AI model services.

## Prerequisites

- Python 3.11
- PostgreSQL 15+

## Setup

1. Navigate to the backend directory:
   ```bash
   cd chest-xray-genai/backend
   ```

2. Create and activate a virtual environment:
   ```bash
   python -m venv .venv
   # Windows PowerShell
   .\.venv\Scripts\Activate.ps1
   # Linux/macOS
   source .venv/bin/activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. Configure environment variables:
   ```bash
   cp .env.example .env
   ```
   Update `DATABASE_URL`, `SECRET_KEY`, and other settings in `.env`.

5. Run database migrations (once configured):
   ```bash
   alembic upgrade head
   ```

## Running the Server

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

## Running Tests

```bash
pytest
```
