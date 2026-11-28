# ForgeAI

ForgeAI is an autonomous AI Agent Factory. This repository contains an independent React frontend and FastAPI backend. The document intelligence subsystem parses PDF, DOCX, TXT, and CSV files, chunks extracted text with provenance, creates embeddings, and stores them in persistent, knowledge-base-isolated Chroma collections for semantic retrieval.

Agent generation, interview/groundability workflows, evaluation, and optimization engines are intentionally out of scope.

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

The first semantic ingestion/search loads the configured Sentence Transformers model (`sentence-transformers/all-MiniLM-L6-v2` by default), which may download model files on first use. Tests use an injected deterministic mock and do not download a model.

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
The New Build page uploads documents to the backend and displays API-returned processing status, chunk counts, and knowledge-base totals.

Useful frontend commands:

```bash
npm run build
npm run dev
```

## Configuration

Backend settings are read from environment variables or `backend/.env`; see [backend/.env.example](./backend/.env.example). Important document settings include:

- `DOCUMENT_STORAGE_DIR`: raw uploaded files, separate from vector storage.
- `CHROMA_PERSIST_DIR`: persistent Chroma database directory.
- `MAX_UPLOAD_SIZE_MB`: per-file upload size limit.
- `CHUNK_SIZE` and `CHUNK_OVERLAP`: character chunking configuration.
- `EMBEDDING_MODEL_NAME`: Sentence Transformers model identifier.

Frontend build-time settings use `frontend/.env`; see [frontend/.env.example](./frontend/.env.example). Do not put secrets in frontend environment variables because Vite exposes `VITE_*` values to the browser.

## Document API

All paths below are relative to `/api`. Errors use an `{"error":{"code":"...","message":"..."}}` response shape.

| Method | Path | Purpose |
| --- | --- | --- |
| `POST` | `/documents/upload` | Multipart upload. Repeat the `files` field for multiple PDF, DOCX, TXT, or CSV files. Optional form fields: `knowledge_base_id` to append to an existing base and `knowledge_base_name` when creating a base. If omitted, the server creates a knowledge base. Each file result includes processing status, SHA-256, chunk count, duplicate flag, and any error. |
| `GET` | `/documents/{document_id}` | Get document metadata and processing state. |
| `GET` | `/documents/knowledge-bases/{knowledge_base_id}` | Get knowledge-base metadata, real document/chunk totals, and its documents. |
| `POST` | `/documents/knowledge-bases/{knowledge_base_id}/search` | JSON body: `{"query":"...","top_k":5,"document_ids":["optional-uuid"]}`. Returns matching text, distance, chunk/document IDs, filename, and available page/row/paragraph provenance. |
| `DELETE` | `/documents/{document_id}` | Delete document metadata, raw upload, and associated vector chunks. |

Use the knowledge-base ID returned by upload for subsequent search and upload requests. Collections are isolated per knowledge base; failed files are recorded with an error and are not indexed.

## Storage and limitations

Raw uploads and Chroma's persistent database are stored under the configured backend storage directory by default and are excluded from Git. SQLite stores knowledge-base and document metadata. The current service uses local persistent storage and a single configured embedding model; it does not yet include authentication, cloud object storage, background job processing, OCR for scanned PDFs, or lifecycle management for model caches.

## Structure

```text
backend/     FastAPI application, configuration, schemas, services, parsers, tests
frontend/    React + TypeScript + Vite application
artifacts/   Reserved for generated artifacts
demo_data/   Reserved for sample/demo data
docs/        Project documentation
```
