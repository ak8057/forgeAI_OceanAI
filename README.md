# ForgeAI

ForgeAI is an autonomous AI Agent Factory. This repository contains the independent frontend and backend foundations; agent generation, RAG, evaluation, and optimization are intentionally out of scope for this initial setup.

## Requirements

- Node.js 20.19+ or 22.12+
- Python 3.11+

## Backend

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
uvicorn app.main:app --reload
```

The API is available at `http://127.0.0.1:8000`. Interactive API documentation is at `http://127.0.0.1:8000/docs`.

Run the backend tests from `backend/`:

```bash
python -m pytest
```

## Frontend

In another terminal:

```bash
cd frontend
npm install
cp .env.example .env
npm run dev
```

Open the Vite URL (normally `http://localhost:5173`). The frontend API client uses `VITE_API_BASE_URL`, which defaults to `http://127.0.0.1:8000/api`; the Overview page includes a live API connection check.

Useful frontend commands:

```bash
npm run build
npm run dev
```

## Configuration

Backend settings are read from environment variables or `backend/.env`; see [backend/.env.example](./backend/.env.example). Frontend build-time settings use `frontend/.env`; see [frontend/.env.example](./frontend/.env.example). Do not put secrets in frontend environment variables because Vite exposes `VITE_*` values to the browser.

## Structure

```text
backend/     FastAPI application, configuration, schemas, services, tests
frontend/    React + TypeScript + Vite application
artifacts/   Reserved for generated artifacts
demo_data/   Reserved for sample/demo data
docs/        Project documentation
```
