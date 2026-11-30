# ForgeAI

ForgeAI is an autonomous AI Agent Factory built with a FastAPI backend and a React + TypeScript frontend. Given a natural-language brief and domain documents (`PDF`, `DOCX`, `TXT`, `CSV`), ForgeAI interviews the user, verifies whether every requested capability is grounded in uploaded knowledge or configured tools, compiles a strict versioned `AgentDefinition`, generates evidence-linked evaluation suites, runs an evaluation judge, optimizes failing configurations over bounded iterations, and executes any approved agent through a generic runtime.

---

## 1. Project Overview

- **What ForgeAI is**: An end-to-end, evidence-first pipeline for designing, validating, evaluating, optimizing, and executing domain-grounded AI agents.
- **Problem it solves**: Ad-hoc prompt engineering often invents unsupported capabilities, leaks across knowledge bases, lacks citation provenance, or silently degrades when prompts are tweaked. ForgeAI enforces groundability checks before building, requires evidence-backed test suites, blocks regressions during optimization, and keeps every version auditable.
- **Why an Agent Factory is useful**: A single generic runtime and lifecycle workflow can produce distinct agents for completely different domains (such as an **HR Policy Assistant** and a **Ship-Spare Parts Assistant**) without domain-specific code changes.
- **Main capabilities**:
  - Provenance-preserving document ingestion and per-knowledge-base ChromaDB isolation.
  - Bounded 5-question intake interviewer producing validated `RequirementsDocument` JSON.
  - Groundability Guard classifying requirements against retrieved chunks and allowlisted tool/integration registries.
  - Versioned declarative `AgentDefinition` blueprints with explicit approval and capability boundaries.
  - Automatic 20-case evaluation generation (`ANSWERABLE`, `OUT_OF_SCOPE`, `EDGE_CASE`) with deterministic topic coverage.
  - Evaluation Judge with deterministic + blinded semantic scoring and safe partial-run persistence on provider errors.
  - Critic-Optimizer loop (max 3 iterations) with strict non-regression acceptance rules.
  - Generic Agent Runtime and Playground UI supporting any approved `AgentDefinition`.

---

## 2. End-to-End Project Flowchart

```mermaid
flowchart TD
    A["User Brief + Source Documents (PDF/DOCX/TXT/CSV)"] --> B["Document Intelligence (Parse, Chunk, Embed, KB-Isolated Chroma)"]
    B --> C["Intake Interviewer (Inspect Sources + <= 5 Questions)"]
    C --> D["Validated Requirements JSON"]
    D --> E["Groundability Guard (Evidence & Tool Registry Check)"]
    E -->|Unsupported / Unconfigured| F["Explicitly Marked Unsupported / Unresolved"]
    E -->|Grounded / Implementable| G["Agent Generator"]
    F --> G
    G --> H["Declarative AgentDefinition (Versioned JSON)"]
    H --> I["Evaluation Generator (20 Cases + Topic Coverage)"]
    I --> J["Evaluation Set"]
    J --> K["Evaluation Judge (Agent Execution + 4-Metric Scoring)"]
    K -->|Provider / Rate-Limit Error| L["FAILED Partial Run (Cases Retained, No Complete Scorecard)"]
    K -->|Completed Scorecard| M["Critic-Optimizer (<= 3 Iterations)"]
    M --> N["Final Accepted Agent + Scorecard + Audit Report"]
    N --> O["Generic Agent Runtime & Playground"]
```

---

## 3. System Architecture Diagram

```mermaid
flowchart LR
    UI["React + Vite Frontend (New Build, Evaluation Lab, Optimization History, Playground)"] -->|HTTP / JSON /api| API["FastAPI Backend"]

    subgraph Core_Services["Backend Services"]
        DOC["Document Intelligence (PyMuPDF, python-docx, CSV/TXT, Chunker)"]
        INT["Intake & Groundability Services"]
        GEN["Agent & Evaluation Generators"]
        JUDGE["Evaluation Judge"]
        OPT["Critic-Optimizer"]
        RT["Generic Agent Runtime"]
        REG["Tool & Integration Registries (Allowlisted)"]
        LLM["LLMProvider Abstraction (Groq / OpenAI-Compatible / Ollama / Mock)"]
    end

    API --> DOC
    API --> INT
    API --> GEN
    API --> JUDGE
    API --> OPT
    API --> RT

    DOC --> EMB["Sentence Transformers (all-MiniLM-L6-v2)"]
    EMB --> CHROMA["ChromaDB (Isolated per knowledge_base_id)"]
    INT --> LLM
    GEN --> LLM
    JUDGE --> LLM
    OPT --> LLM
    RT --> LLM
    INT --> REG
    GEN --> REG
    RT --> REG
    DOC --> SQLITE["SQLite (forgeai.db: KBs, Docs, Sessions, Agents, Sets, Runs, Optimizations, Executions)"]
    INT --> SQLITE
    GEN --> SQLITE
    JUDGE --> SQLITE
    OPT --> SQLITE
    RT --> SQLITE
```

**Data flow summary**:
1. Uploaded files are parsed with location provenance (`page_number`, `row_number`, `paragraph_index`), stored on disk, embedded with `sentence-transformers/all-MiniLM-L6-v2`, and indexed into a Chroma collection scoped strictly to one `knowledge_base_id`.
2. Intake, Groundability, Generators, Judge, Optimizer, and Runtime share a single `LLMProvider` interface and persist every intermediate artifact as strict Pydantic-validated JSON in SQLite.
3. `ToolRegistry` and `IntegrationRegistry` act as a strict allowlist during Groundability, Agent Generation, and Runtime execution.

---

## 4. Agent Execution Flowchart

```mermaid
flowchart TD
    Q["User Query (+ Optional Tool Requests)"] --> L["Load Approved AgentDefinition & Exact Version"]
    L -->|Not Approved or Invalid| E1["409 Reject (agent_not_approved / agent_definition_invalid)"]
    L -->|Approved & KB Valid| S["Check Scope, Prohibited Topics & Unavailable Capabilities"]
    S -->|Prohibited or Unavailable| R1["REFUSED Response (Honest Boundary Reported)"]
    S -->|In Scope| T["Validate Tool Requests Against Allowlisted Registries"]
    T -->|Unregistered / Unauthorized| R2["REFUSED Response (No Execution)"]
    T -->|Authorized & Handler Ready| RET["Retrieve Top-K Chunks (Assigned KB Only)"]
    RET -->|Cross-KB Violation| E2["409 Abort (retrieval_knowledge_base_violation)"]
    RET -->|Verified Evidence| GEN["Grounded LLM Generation via LLMProvider"]
    GEN -->|Provider / Rate-Limit Error| E3["503 PROVIDER_ERROR Persisted Separately"]
    GEN -->|Generated Answer| VAL["Extract [[doc=...;chunk=...]] Citations & Validate Output Contract"]
    VAL --> OUT["Persist Execution & Return Answer, Citations, Evidence & Contract Status"]
```

---

## 5. Critic-Optimizer Flowchart

```mermaid

flowchart TD
    START["Start Optimization (Approved Agent + Complete Baseline Run)"]

    START -->|Incomplete or Provider Contaminated Baseline| STOP0["409 Reject Baseline: Valid Comparison Unavailable"]
    START --> LOOP{"Iteration <= 3?"}

    LOOP -->|No| DONE["Stop: Maximum 3 Iterations Reached"]
    LOOP -->|Yes| CRITIC["Critic: Classify Failed Cases - 8 Categories, Excluding PROVIDER_FAILURE"]

    CRITIC -->|Provider Failure Found| FAIL["Stop: Mark FAILED - Valid Comparison Unavailable"]
    CRITIC -->|Zero Actionable Failures| EARLY1["Stop Early: All Cases Pass"]
    CRITIC -->|Actionable Quality Failures| PROP["Optimizer: Propose Safe Targeted Changes and Validate Invariants"]

    PROP -->|No New Safe Changes| EARLY2["Stop Early: No Additional Improvements"]
    PROP --> CAND["Persist Candidate Version - is_accepted = false"]

    CAND --> EVAL["Re-Evaluate Candidate on Same Evaluation Set"]

    EVAL -->|Incomplete or Provider Error| FAIL
    EVAL -->|Complete Scorecard| GATE{"Overall Improved and No Regressions?"}

    GATE -->|Yes| ACC["Mark Candidate ACCEPTED and Update Accepted Version"]
    ACC --> PERF{"Perfect Score?"}

    PERF -->|Yes| EARLY3["Stop Early: Perfect Score Achieved"]
    PERF -->|No| LOOP

    GATE -->|No - Regression or No Gain| REJ["Record REJECTED with Reason; Keep Prior Accepted Version"]

    REJ --> LOOP_STOP["Stop Early and Preserve Rejected Candidate for Audit"]
```



---

## 6. Nine Development Phases

1. **Phase 1 — Foundation**: FastAPI application skeleton, Pydantic settings, SQLite session setup, structured logging, health/system endpoints, and React + Tailwind CSS dashboard shell.
2. **Phase 2 — Document Intelligence**: Multi-format parsers (`PyMuPDF` for PDF, `python-docx` for DOCX, TXT, CSV), overlapping provenance chunking, Sentence Transformers embeddings, and KB-isolated ChromaDB vector storage.
3. **Phase 3 — Intake Interviewer**: Representative document context inspection, <=5-question clarification loop, editable validated `RequirementsDocument` JSON, and requirements artifact export.
4. **Phase 4 — Groundability Guard**: Requirement-by-requirement verification against retrieved chunks and `ToolRegistry`/`IntegrationRegistry`, classifying `DOCUMENT_SUPPORTED`, `TOOL_SUPPORTED`, `IMPLEMENTABLE`, `NOT_IMPLEMENTED`, `UNCONFIGURED_DEPENDENCY`, `NEEDS_CLARIFICATION`, or `UNSUPPORTED`.
5. **Phase 5 — Agent Generator**: Compiles completed groundability outputs into immutable versioned `AgentDefinition` blueprints (`DRAFT` / `APPROVED`), preserving unsupported capabilities and unresolved dependencies explicitly.
6. **Phase 6 — Evaluation Generator**: Versioned prompt (`v3.0.0`) generating 20 evidence-linked test cases across `ANSWERABLE`, `OUT_OF_SCOPE`, and `EDGE_CASE` with sentence-exact provenance and deterministic topic coverage checks.
7. **Phase 7 — Evaluation Judge**: Executes saved test sets against the exact agent version and assigned KB, scores `correctness`, `groundedness`, `refusal`, and `citation` (0–1) using deterministic rules plus blinded semantic fallback, preserves partial results on provider failure, and displays results in **Evaluation Lab**.
8. **Phase 8 — Critic-Optimizer**: Diagnoses 8 root-cause failure categories, proposes safe targeted configuration changes, evaluates candidates over a maximum of 3 iterations with strict non-regression acceptance gates, and displays audit history in **Optimization History**.
9. **Phase 9 — Generic Agent Runtime & Demonstrations**: Reusable execution engine for any approved `AgentDefinition`, **Playground** UI, **HR Policy Assistant** verification, and **Ship-Spare Parts Assistant** second-domain demonstration.

---

## 7. Technology Stack

- **Backend (`backend/requirements.txt`)**:
  - Python `3.11+` (tested on Python `3.14.3`)
  - `fastapi>=0.115,<1.0`, `uvicorn[standard]>=0.34,<1.0`, `pydantic-settings>=2.7,<3.0`
  - `sqlalchemy>=2.0,<3.0` (SQLite)
  - `chromadb>=0.6,<2.0`, `sentence-transformers>=3.3,<6.0` (`all-MiniLM-L6-v2`)
  - `PyMuPDF>=1.24,<2.0`, `python-docx>=1.1,<2.0`, `python-multipart>=0.0.20,<1.0`
  - `httpx>=0.28,<1.0`, `pytest>=8.3,<9.0`
- **Frontend (`frontend/package.json`)**:
  - React `^18.3.1`, TypeScript `~5.7.2`, Vite `^6.0.7`
  - `react-router-dom ^7.18.7`, `axios ^1.7.9`, `lucide-react ^0.468.0`
  - `tailwindcss ^3.4.17`, `@radix-ui/react-slot ^1.5.0`, `class-variance-authority ^0.7.1`
- **LLM Providers**: `groq` (default OpenAI-compatible endpoint `https://api.groq.com/openai/v1`, model `openai/gpt-oss-120b`), `openai-compatible`, `ollama`, and `mock` for deterministic offline execution.

---

## 8. Repository Structure

```text
.
├── README.md
├── artifacts/
│   ├── hr_policy_assistant/        # Exported HR live-Groq artifacts + mocked Phase 8/9 verification
│   └── ship_spares_assistant/      # Ship-Spare Parts Assistant end-to-end mocked demo artifacts
├── backend/
│   ├── .env.example                # Safe environment template (no secrets)
│   ├── requirements.txt            # Python dependencies
│   ├── prompts/                    # Versioned evaluation-generator prompts (v3.0.0)
│   ├── scripts/
│   │   └── run_demonstrations.py   # Offline reproducible demo runner & artifact exporter
│   ├── app/
│   │   ├── api/                    # FastAPI routers (documents, intake, groundability, agents, evaluations, judge, optimization, runtime, llm, routes)
│   │   ├── core/                   # Settings, SQLAlchemy DB, logging
│   │   ├── models/                 # ORM tables for all 9 phases
│   │   ├── schemas/                # Strict Pydantic v2 models
│   │   └── services/               # Parsers, embeddings, vector store, intake, groundability, generators, judge, optimizer, runtime
│   └── tests/                      # Full pytest suite (134 mocked/deterministic tests)
├── demo_data/
│   └── ship_spares/                # Synthetic ship-spares CSV catalogue & supplier specifications
├── docs/
│   └── FINAL_REPORT.md             # Phase 1–9 completion matrix, results & limitations
└── frontend/
    ├── package.json
    └── src/
        ├── lib/api.ts              # Typed Axios client
        └── pages/                  # Overview, NewBuild, EvaluationLab, OptimizationHistory, Playground
```

---

## 9. Setup and Installation

### Prerequisites
- Python `3.11+`
- Node.js `20.19+` or `22.12+`

### Backend Setup
```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
```

### Configuring Groq or Mock Mode Securely
Edit `backend/.env` (never commit `.env` files or place secrets in `frontend/.env`):
- **Live Groq mode**:
  ```env
  LLM_PROVIDER=groq
  LLM_BASE_URL=https://api.groq.com/openai/v1
  LLM_MODEL=openai/gpt-oss-120b
  LLM_API_KEY=your-groq-api-key
  ```
- **Offline deterministic mock mode** (when Groq quota is unavailable):
  ```env
  LLM_PROVIDER=mock
  ```

Run the backend API:
```bash
cd backend
.venv/bin/uvicorn app.main:app --reload
```
API docs are served at `http://127.0.0.1:8000/docs`.

### Frontend Setup
```bash
cd frontend
npm install
cp .env.example .env
npm run dev
```
Open `http://localhost:5173`. Run production checks with:
```bash
cd frontend
npx tsc -b --noEmit && npm run build
```

---

## 10. Running Demonstrations

### Offline Reproducible Demo Script (HR + Ship-Spare Parts)
Runs both demonstrations end-to-end through the real FastAPI routers using isolated temporary storage and deterministic mocks (zero live Groq calls):
```bash
cd backend
.venv/bin/python scripts/run_demonstrations.py
```

### Interactive UI Walkthrough (Either Domain)
1. **Upload & Index**: In **New Build**, upload the 3 HR PDFs (or the 3 files in `demo_data/ship_spares/`) to create an isolated knowledge base.
2. **Brief & Intake**: Enter the domain brief, complete the clarifying interview, and finalize requirements JSON.
3. **Groundability & Agent Blueprint**: Run Groundability, generate the `AgentDefinition`, and click **Approve definition**.
4. **Evaluation Lab**: Open **Evaluation Lab**, generate a 20-case evaluation set, and run the Judge to inspect case-level scores and scorecards.
5. **Optimization History**: Open **Optimization History** to run Critic-Optimizer (up to 3 iterations) and inspect accepted/rejected modifications.
6. **Playground**: Open **Playground**, select any approved agent, and run domain queries with verified citations and refusal checks.

---

## 11. API Overview

All paths are relative to `/api`. Errors follow `{"error": {"code": "...", "message": "..."}}`.

### System & LLM Diagnostics
| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Service health check |
| `GET` | `/system/info` | Application name and version |
| `GET` | `/llm/info` | Active LLM provider, model, and mode (no secret exposure) |
| `POST` | `/llm/diagnostics` | Execute one live structured-output probe |

### Document Intelligence
| Method | Path | Purpose |
| --- | --- | --- |
| `POST` | `/documents/upload` | Upload & index PDF, DOCX, TXT, CSV files into a KB |
| `GET` | `/documents/knowledge-bases` | List all knowledge bases with document & chunk counts |
| `GET` | `/documents/knowledge-bases/{knowledge_base_id}` | Get KB details and document statuses |
| `GET` | `/documents/{document_id}` | Get metadata for a document |
| `POST` | `/documents/knowledge-bases/{knowledge_base_id}/search` | Semantic search scoped to one KB with provenance |
| `DELETE` | `/documents/{document_id}` | Delete document metadata, raw upload, and vector chunks |

### Intake, Groundability & Agent Definitions
| Method | Path | Purpose |
| --- | --- | --- |
| `POST` | `/intake/sessions` | Start intake interview for a brief + KB |
| `GET` | `/intake/sessions/{session_id}` | Retrieve session state and document inventory |
| `POST` | `/intake/sessions/{session_id}/answer` | Submit answer or skip current question (max 5) |
| `POST` | `/intake/sessions/{session_id}/finalize` | Finalize/save validated requirements JSON |
| `GET` | `/intake/sessions/{session_id}/requirements` | Retrieve completed requirements JSON |
| `POST` | `/intake/sessions/{session_id}/groundability` | Evaluate requirements against KB evidence & registries |
| `GET` | `/intake/sessions/{session_id}/groundability` | Retrieve groundability report |
| `POST` | `/agents` | Generate versioned `AgentDefinition` from session |
| `GET` | `/agents` | List latest accepted agent definitions |
| `GET` | `/agents/{agent_id}` | Retrieve latest accepted agent definition |
| `PATCH` | `/agents/{agent_id}` | Save new version with updated `retrieval_config` |
| `POST` | `/agents/{agent_id}/approve` | Persist an approved version for runtime execution |

### Evaluation Sets & Judge
| Method | Path | Purpose |
| --- | --- | --- |
| `POST` | `/agents/{agent_id}/evaluation-sets` | Generate 20-case evidence-linked evaluation set |
| `GET` | `/agents/{agent_id}/evaluation-sets` | List evaluation sets for an agent |
| `GET` | `/evaluation-sets` | List all evaluation sets |
| `GET` | `/evaluation-sets/{evaluation_set_id}` | Retrieve set, topic coverage, and test cases |
| `GET` | `/evaluation-sets/{evaluation_set_id}/cases/{test_case_id}` | Retrieve a single test case |
| `POST` | `/evaluation-sets/{evaluation_set_id}/runs` | Execute Judge against exact agent version & KB |
| `GET` | `/evaluation-runs/{evaluation_run_id}` | Retrieve run status, error, and scorecard |
| `GET` | `/evaluation-runs/{evaluation_run_id}/cases` | Retrieve persisted case results |
| `GET` | `/evaluation-runs/{evaluation_run_id}/scorecard` | Retrieve aggregate scorecard |
| `GET` | `/agents/{agent_id}/evaluation-runs` | List historical evaluation runs for an agent |

### Critic-Optimizer & Generic Runtime
| Method | Path | Purpose |
| --- | --- | --- |
| `POST` | `/agents/{agent_id}/optimizations` | Run Critic-Optimizer loop (max 3 iterations) |
| `GET` | `/agents/{agent_id}/optimizations` | List optimization runs for an agent |
| `GET` | `/optimizations/{optimization_run_id}` | Retrieve optimization run and scorecards |
| `GET` | `/optimizations/{optimization_run_id}/iterations` | List all iterations for an optimization run |
| `GET` | `/optimizations/{optimization_run_id}/iterations/{iteration_number}` | Retrieve one optimization iteration |
| `GET` | `/agents/{agent_id}/accepted` | Retrieve the currently accepted `AgentDefinition` |
| `GET` | `/runtime/agents/{agent_id}` | Retrieve runtime readiness & declarative metadata |
| `POST` | `/runtime/agents/{agent_id}/execute` | Execute a query against an approved agent |
| `GET` | `/runtime/agents/{agent_id}/executions` | Retrieve persisted runtime execution history |

---

## 12. Evaluation and Optimization

- **Test-case categories**: `ANSWERABLE` (`ANSWER_WITH_EVIDENCE`), `OUT_OF_SCOPE` (`REFUSE`), and `EDGE_CASE` (`CLARIFY` or `REFUSE`).
- **Four Judge metrics (0–1)**: `correctness_score`, `groundedness_score`, `refusal_score`, `citation_score`.
- **Overall case & scorecard formula**: `0.35 * correctness + 0.30 * groundedness + 0.20 * refusal + 0.15 * citation` (pass requires `overall >= 0.7` and zero failure category).
- **Judge failure categories**: `ANSWER_MISMATCH`, `UNSUPPORTED_CLAIM`, `REFUSAL_MISMATCH`, `CLARIFICATION_MISMATCH`, `INVALID_CITATION`, `MISSING_EVIDENCE`, `MODEL_ERROR`.
- **Critic diagnosis categories**: `RETRIEVAL_MISS`, `PROMPT_DEFECT`, `HALLUCINATION`, `WRONG_REFUSAL`, `CITATION_FAILURE`, `TOOL_FAILURE`, `PROVIDER_FAILURE`, `OTHER`.
- **Partial provider-failure handling**: If a provider rate-limit or outage occurs mid-evaluation, completed cases are retained, run status is set to `FAILED`, any partial scorecard is marked `complete: false` with `evaluated_cases`/`not_run_cases`, and Critic-Optimizer refuses to use incomplete or `MODEL_ERROR`-contaminated runs as baselines.
- **Optimization acceptance criteria (max 3 iterations)**: Candidates must strictly improve overall score (`> 0.0001`), cannot regress `groundedness`, `refusal`, `citation`, or `pass_rate`, cannot drop `correctness` by more than `0.05`, and must preserve all previously passing test cases.

---

## 13. Demonstration Results

### Demonstration 1 — HR Policy Assistant
- **Live Groq Artifacts (Preserved in `artifacts/hr_policy_assistant/`)**:
  - Completed intake (`331b8d8c-5566-4cc0-bfb3-567c14f1ee53`), completed Groundability (`9cf9cc0f-80f2-5ba9-a4f8-c3737e8f6df8`: `3` supported, `1` unsupported, `2` unconfigured, `3` clarification, `10` implementable), `AgentDefinition v1.0.0`, and evaluation set `v23` (`fcff7582-724a-47ad-84e0-929f3303a6e8`).
  - Live Judge run `db0006dd-1bbb-48cc-be7e-67d518bb4dc4` reached **8 of 20 cases** (`5` passed, `3` failed: Case 2 `INVALID_CITATION`, Cases 7–8 `MODEL_ERROR`) before hitting Groq rate limits; status is `FAILED` with `scorecard: null`. **No complete live HR scorecard exists.**
- **Mocked Deterministic Verification (`mocked_runtime_and_optimization_verification.json`)**:
  - Evaluation set (`v3.0.0`, `20` cases) -> Optimization improved `v1.0.1 -> v1.0.3` over `3` iterations (`0.7553 -> 0.7836`, `11/20 -> 12/20` passed).
  - Generic runtime answered supported leave/sick/expense questions with citations (`3 COMPLETED`) and refused legal advice / personal salary / HR portal SSO (`1 REFUSED`).

### Demonstration 2 — Ship-Spare Parts Assistant (Mocked End-to-End)
- Built from synthetic CSV + supplier specification docs in `demo_data/ship_spares/` through the exact same generic APIs (`artifacts/ship_spares_assistant/`).
- Groundability: `14` requirements (`8` document-supported, `1` unsupported, `1` unconfigured ERP dependency, `1` clarification, `3` implementable).
- Evaluation set (`v3.0.0`, `20` cases): `100.0%` leaf topic coverage.
- Optimization (mock): `v1.0.1 -> v1.0.2` in `1` accepted iteration (`0.8023 -> 0.8083`, `13/20 -> 14/20` passed).
- Generic runtime (mock): `3 COMPLETED` grounded responses with verified citations and `1 REFUSED` response on automated ERP purchase order & live warehouse stock.

---

## 14. Security and Limitations

- **Secret handling**: API keys belong only in `backend/.env` (gitignored); `frontend/.env` must never contain secrets; `GET /api/llm/info` never returns keys.
- **Knowledge-base isolation**: ChromaDB collections and `AgentRuntimeService`/`EvaluationJudgeService` search calls enforce single-KB isolation and raise `409 retrieval_knowledge_base_violation` if any chunk crosses KB boundaries.
- **Tool allowlisting & no arbitrary code execution**: Only tools registered in `ToolRegistry`/`IntegrationRegistry`, marked `configured=True`, authorized for the specific operation, and explicitly listed on `AgentDefinition.tools` may execute. ForgeAI never generates or `eval`s arbitrary Python code.
- **Authentication limitations**: SSO, user login, and employee-level record access controls are not implemented; unsupported auth requests are explicitly reported and refused.
- **Document & quota limitations**: Scanned image-only PDFs without embedded text (OCR) are not supported. Live Groq evaluation/optimization requires active Groq quota; when exhausted, only deterministic/mocked verification can run.

---

## 15. Future Improvements

- Real OAuth/SSO authentication and per-user row-level authorization enforcement.
- OCR pipeline for scanned PDFs and multi-modal technical drawings.
- Live read/write ERP and HR portal connectors wired into `ToolRegistry` / `IntegrationRegistry`.
- Async background job queue (e.g., Celery/ARQ) for long-running evaluations and multi-seed optimization sweeps.
