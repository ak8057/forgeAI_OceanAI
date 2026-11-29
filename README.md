# ForgeAI

ForgeAI is an autonomous AI Agent Factory. This repository contains an independent React frontend and FastAPI backend. The document intelligence subsystem parses PDF, DOCX, TXT, and CSV files, chunks extracted text with provenance, creates embeddings, and stores them in persistent, knowledge-base-isolated Chroma collections for semantic retrieval. The intake subsystem uses a shared, provider-independent LLM interface to inspect source documents, conduct a persistent clarification interview, and save validated agent requirements.

Groundability evaluation, declarative agent-definition generation, automatic evaluation-set generation, and a bounded evaluation judge are available. A general-purpose agent runtime, executable tool integrations, and optimization remain out of scope.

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
- `LLM_PROVIDER`: `groq` (default), `ollama`, `openai-compatible`, or explicitly `mock` for deterministic development.
- `LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY`: provider settings. Groq defaults to `https://api.groq.com/openai/v1` and `openai/gpt-oss-120b`. Put the Groq key only in `backend/.env`; never use a `VITE_*` secret.
- `LLM_MAX_OUTPUT_TOKENS`: caps completion size to keep requests within provider token budgets (default `4096`).
- `LLM_TIMEOUT`, `LLM_MAX_RETRIES`, `LLM_RETRY_DELAY_SECONDS`, `LLM_MAX_RETRY_WAIT_SECONDS`: bounded request timeout and retry budget.
- `REQUIREMENTS_STORAGE_DIR`: local directory for generated requirements JSON artifacts.
- `INTAKE_CHUNKS_PER_DOCUMENT`, `INTAKE_MAX_CONTEXT_CHARS`: bounds for representative and brief-targeted source passages sent to the LLM.

The LLM provider is constructed lazily and no request is made at application startup. `GET /llm/info` reports the configured provider/mode without exposing credentials. `POST /llm/diagnostics` performs one live structured-output check. Provider errors are returned explicitly; real providers never silently fall back to mock responses. For offline UI development, set `LLM_PROVIDER=mock` in `backend/.env`; the UI labels this as **MOCK MODE**.

Frontend build-time settings use `frontend/.env`; see [frontend/.env.example](./frontend/.env.example). Do not put secrets in frontend environment variables because Vite exposes `VITE_*` values to the browser.

## Document API

All paths below are relative to `/api`. Errors use an `{"error":{"code":"...","message":"..."}}` response shape.

| Method | Path | Purpose |
| --- | --- | --- |
| `POST` | `/documents/upload` | Multipart upload. Repeat the `files` field for multiple PDF, DOCX, TXT, or CSV files. Optional form fields: `knowledge_base_id` to append to an existing base and `knowledge_base_name` when creating a base. If omitted, the server creates a knowledge base. Each file result includes processing status, SHA-256, chunk count, duplicate flag, and any error. |
| `GET` | `/documents/knowledge-bases` | List existing knowledge bases with actual document and chunk totals. |
| `GET` | `/documents/{document_id}` | Get document metadata and processing state. |
| `GET` | `/documents/knowledge-bases/{knowledge_base_id}` | Get knowledge-base metadata, real document/chunk totals, and its documents. |
| `POST` | `/documents/knowledge-bases/{knowledge_base_id}/search` | JSON body: `{"query":"...","top_k":5,"document_ids":["optional-uuid"]}`. Returns matching text, distance, chunk/document IDs, filename, and available page/row/paragraph provenance. |
| `DELETE` | `/documents/{document_id}` | Delete document metadata, raw upload, and associated vector chunks. |

Use the knowledge-base ID returned by upload for subsequent search and upload requests. Collections are isolated per knowledge base; failed files are recorded with an error and are not indexed.

## Intake and requirements API

All paths are relative to `/api`; errors use the same structured `error` envelope. Intake sessions and build IDs are persisted in SQLite. The question cap is enforced by the service: at most five questions are emitted per session, including skipped questions.

| Method | Path | Purpose |
| --- | --- | --- |
| `POST` | `/intake/sessions` | Start an intake session with `{"brief":"...","knowledge_base_id":"..."}`. Inspects indexed source documents and returns the initial analysis and, if needed, one clarification question. |
| `GET` | `/intake/sessions/{session_id}` | Restore the session, conversation, question count, analysis, inventory, and requirements. |
| `POST` | `/intake/sessions/{session_id}/answer` | Submit `{"answer":"..."}` or `{"skip":true}` for the active question. |
| `POST` | `/intake/sessions/{session_id}/finalize` | Generate and persist requirements when the interview is ready. An optional validated `requirements_override` saves user edits. |
| `GET` | `/intake/sessions/{session_id}/requirements` | Retrieve the completed requirements document. |
| `GET` | `/llm/info` | Report provider, model, inference mode, and whether required configuration is present; does not make an LLM request. |
| `POST` | `/llm/diagnostics` | Perform one actual structured-output diagnostic request and report connection, latency, token usage when available, and sanitized error details. |

The document inspector includes at most the configured number of representative and brief-targeted chunks per document and enforces a total context-character budget. Returned inventory entries retain document IDs, chunk evidence IDs, and available page/row/paragraph locations. Requirements artifacts are written as `{build_id}.json` under `REQUIREMENTS_STORAGE_DIR`; filesystem paths are not returned by the API.

## Groundability and agent-definition API

| Method | Path | Purpose |
| --- | --- | --- |
| `POST` | `/intake/sessions/{session_id}/groundability` | Evaluate completed intake requirements against retrieved evidence and configured registries. |
| `GET` | `/intake/sessions/{session_id}/groundability` | Retrieve the persisted evaluation; reports stale results if requirements changed. |
| `POST` | `/agents` | Generate a versioned definition from `{"source_session_id":"..."}`. Requires a completed, current groundability evaluation. |
| `GET` | `/agents` | List the latest definition versions. Optional `source_session_id` filters by intake session. |
| `GET` | `/agents/{agent_id}` | Retrieve the latest persisted definition. |
| `PATCH` | `/agents/{agent_id}` | Save a new version with a validated `retrieval_config` change. |
| `POST` | `/agents/{agent_id}/approve` | Persist an approved version of the definition. Approval does not deploy or execute it. |

Agent definitions are strict versioned JSON stored in SQLite. Generation uses the shared configured LLM provider to order requirement IDs that the completed guard already marked supported; the server constructs prompts and capabilities from those trusted IDs and validated requirements. Only tools/integrations registered, configured, authorized, and supported by the evaluation are included. Unsupported capabilities and unresolved dependencies remain explicit. The definition is declarative; Phase 7 adds only the bounded evaluation executor documented below, not a general-purpose runtime, tool execution, authentication, authorization, employee-level access control, or citation rendering.

## Evaluation sets and judge API

| Method | Path | Purpose |
| --- | --- | --- |
| `POST` | `/agents/{agent_id}/evaluation-sets` | Generate a versioned set of evidence-linked cases from the saved agent and assigned knowledge base. |
| `GET` | `/agents/{agent_id}/evaluation-sets` | List persisted sets and their source prompt versions. |
| `GET` | `/evaluation-sets/{evaluation_set_id}` | Retrieve a set and its cases. |
| `POST` | `/evaluation-sets/{evaluation_set_id}/runs` | Execute saved cases against the exact agent-definition version and assigned knowledge base, then persist a judge run. |
| `GET` | `/evaluation-runs/{evaluation_run_id}` | Retrieve run metadata and the aggregate scorecard, when complete. |
| `GET` | `/evaluation-runs/{evaluation_run_id}/cases` | Retrieve persisted case-level answers, scores, explanations, and evidence IDs. |
| `GET` | `/evaluation-runs/{evaluation_run_id}/scorecard` | Retrieve the aggregate scorecard. Failed partial runs explicitly include evaluated/not-run counts; a scorecard is unavailable if no case completed. |
| `GET` | `/agents/{agent_id}/evaluation-runs` | List historical runs for an agent. |

The Evaluation Lab displays category results, quality scores, failed cases, and run history. The judge combines deterministic answer/evidence/refusal/citation checks with a blinded structured semantic assessment only when lexical answer comparison is ambiguous. Runs are append-only; each run records the agent version, set version, and knowledge-base association. A provider failure stops the run, retains completed case results, and marks any partial scorecard with `complete: false`, evaluated and not-run counts, and the failure reason. The Phase 7 evaluator does not invoke tools; configured tool metadata is treated as non-executable and external actions are not claimed. A full reusable agent runtime is still a later phase.

## Intake workflow manual check

1. Configure a real Groq key in `backend/.env`, or set `LLM_PROVIDER=mock` to exercise the deterministic development provider.
2. Start the backend and frontend using the commands above.
3. In **New Build**, describe the agent, select an existing knowledge base or upload documents, then start intake.
4. Answer or skip the interviewer’s questions. Confirm that the counter never exceeds five and that the document inventory references actual source IDs.
5. Generate requirements, edit the JSON, and save. Refresh the page to verify the session and requirements restore from the backend.
6. Run the groundability evaluation, generate an Agent Blueprint, review the stored definition, and approve it if appropriate. Approval records the definition; it does not execute or deploy an agent.
7. To test connectivity explicitly, execute `POST /api/llm/diagnostics` from the OpenAPI UI or another API client. No diagnostic request runs on startup.

## Storage and limitations

Raw uploads, Chroma's persistent database, and generated requirements artifacts are stored under configured backend directories by default and are excluded from Git. SQLite stores knowledge-base, document, and intake-session metadata. The current service uses local persistent storage and a single configured embedding model; it does not yet include authentication, cloud object storage, background job processing, OCR for scanned PDFs, or lifecycle management for model caches. Real-provider connectivity requires a valid provider configuration and was not claimed by the automated mock-provider test suite.

## Structure

```text
backend/     FastAPI application, configuration, schemas, services, parsers, tests
frontend/    React + TypeScript + Vite application
artifacts/   Reserved for generated artifacts
demo_data/   Reserved for sample/demo data
docs/        Project documentation
```
