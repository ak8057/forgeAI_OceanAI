# ForgeAI — Final Project Report

## 1. Architecture Overview

ForgeAI is an autonomous AI Agent Factory composed of a FastAPI backend, SQLite metadata persistence, ChromaDB per-knowledge-base vector collections, Sentence Transformers embeddings (`all-MiniLM-L6-v2`), a provider-independent `LLMProvider` interface (`groq`, `openai-compatible`, `ollama`, `mock`), and a React + TypeScript + Vite frontend.

Across Phases 1–9, ForgeAI takes a user brief and source documents (`PDF`, `DOCX`, `TXT`, `CSV`) through:
1. **Document Intelligence**: parsing with provenance (`page_number`, `row_number`, `paragraph_index`), chunking, embedding, and KB-isolated Chroma storage.
2. **Intake Interviewer**: source-grounded document inspection, capped 5-question interview, and validated `RequirementsDocument` persistence.
3. **Groundability Guard**: deterministic + semantic classification of every requirement against retrieved evidence and `ToolRegistry`/`IntegrationRegistry`, separating supported capabilities from unsupported/unconfigured dependencies.
4. **Agent Generator**: immutable versioned declarative `AgentDefinition` blueprints bound to the exact `knowledge_base_id`.
5. **Evaluation Generator**: versioned 20-case test sets (`ANSWERABLE`, `OUT_OF_SCOPE`, `EDGE_CASE`) with verified sentence-level chunk provenance and deterministic topic coverage (`v3.0.0`).
6. **Evaluation Judge**: exact-version execution with deterministic + blinded semantic scoring, failure classification, partial-run persistence, and aggregate scorecards.
7. **Critic-Optimizer**: root-cause failure diagnosis (`RETRIEVAL_MISS`, `PROMPT_DEFECT`, `HALLUCINATION`, `WRONG_REFUSAL`, `CITATION_FAILURE`, `TOOL_FAILURE`, `PROVIDER_FAILURE`, `OTHER`), bounded safe modifications (max 3 iterations), and strict non-regression acceptance gating.
8. **Generic Agent Runtime & Playground**: domain-agnostic execution engine for any approved `AgentDefinition` with KB isolation, scope/refusal enforcement, allowlisted tool validation, provenance citations, output-contract validation, and execution history.

---

## 2. Feature Completion Matrix (All 9 Phases)

| Phase | Assignment Requirement | Verification Status | Evidence |
| --- | --- | --- | --- |
| 1. Foundation | FastAPI + React/Vite scaffold, config, health & DB setup | **Implemented and tested** | `backend/app/main.py`, `tests/test_api.py` |
| 2. Document Intelligence | PDF/DOCX/TXT/CSV parsing, provenance chunking, Chroma KB isolation | **Implemented and tested** | `backend/app/services/document_intelligence.py`, `tests/test_document_api.py`, `tests/test_vector_store.py` |
| 3. Intake Interviewer | Source inspection, <=5 clarifying questions, requirements JSON | **Implemented, live-Groq-verified (HR), mock-tested** | `backend/app/services/intake_service.py`, `artifacts/hr_policy_assistant/intake_and_requirements.json`, `tests/test_intake_api.py` |
| 4. Groundability Guard | Evidence & registry classification, stale detection | **Implemented, live-Groq-verified (HR), mock-tested** | `backend/app/services/groundability.py`, `artifacts/hr_policy_assistant/groundability_report.json`, `tests/test_groundability_api.py` |
| 5. Agent Generator | Strict versioned `AgentDefinition`, approval & retrieval versioning | **Implemented, live-Groq-verified (HR), mock-tested** | `backend/app/services/agent_generator.py`, `artifacts/hr_policy_assistant/agent_definition_v1_0_0.json`, `tests/test_agent_generator.py` |
| 6. Evaluation Generator | >=20 evidence-linked cases, topic coverage, prompt versioning | **Implemented, partially live-Groq-verified (v1.9.0 HR), mock-tested (v3.0.0)** | `backend/app/services/evaluation_generator.py`, `artifacts/hr_policy_assistant/evaluation_set_v23.json`, `tests/test_evaluation_generator.py` |
| 7. Evaluation Judge | Exact-version execution, 4 scores, partial-failure safety, Evaluation Lab UI | **Implemented, partially live-Groq-verified (8/20 HR), mock-tested** | `backend/app/services/evaluation_judge.py`, `artifacts/hr_policy_assistant/interrupted_evaluation_run.json`, `tests/test_evaluation_judge.py` |
| 8. Critic-Optimizer | 8 failure classes, bounded edits, <=3 iterations, Optimization History UI | **Implemented and mock-verified** (live Groq blocked by quota) | `backend/app/services/optimizer.py`, `artifacts/ship_spares_assistant/mocked_judge_and_optimization_results.json`, `tests/test_optimization.py` |
| 9. Generic Runtime & Demos | Reusable approved-agent runtime, Playground UI, HR & Ship-Spares demos | **Implemented and mock-verified** (live Groq blocked by quota) | `backend/app/services/agent_runtime.py`, `frontend/src/pages/Playground.tsx`, `tests/test_runtime_and_demos.py` |

Unimplemented optional capabilities (explicitly out of scope and never claimed):
- Live SSO / user authentication / employee-level access control.
- OCR for scanned image-only PDFs.
- Pre-built external HR portal or ERP purchase-order execution connectors.

---

## 3. Demonstration 1 — HR Policy Assistant

### Preserved Live-Groq Artifacts (`artifacts/hr_policy_assistant/`)
- **Knowledge Base**: `cb261208-68e9-4c59-8919-ebc595ee0c6c` with 3 synthetic Northstar Services PDFs (`01_Employee_Handbook.pdf`, `02_Leave_and_Attendance_Policy.pdf`, `03_Expenses_and_Reimbursement_Policy.pdf`).
- **Intake & Requirements**: Session `331b8d8c-5566-4cc0-bfb3-567c14f1ee53` (`COMPLETED`).
- **Groundability**: Evaluation `9cf9cc0f-80f2-5ba9-a4f8-c3737e8f6df8` (`19` requirements: `3` supported, `1` unsupported, `2` unconfigured dependencies, `3` needs clarification, `10` implementable).
- **Agent Definition**: `dd310405-294c-4e36-857c-e7ca1c8347f4` `v1.0.0` (`DRAFT`).
- **Evaluation Set**: Set `v23` (`fcff7582-724a-47ad-84e0-929f3303a6e8`, prompt `1.9.0`, `20` cases).
- **Interrupted Live Judge Run**: Run `db0006dd-1bbb-48cc-be7e-67d518bb4dc4` (`FAILED` at 8/20 cases due to Groq rate limits; `5` passed, `3` failed including `INVALID_CITATION` on Case 2 and `MODEL_ERROR` on Cases 7–8; `scorecard: null` so no misleading complete scorecard was fabricated).
- **Complete Live HR Scorecard**: **Unavailable / Blocked by Groq quota.**

### Mocked Offline Verification (`mocked_runtime_and_optimization_verification.json`)
- **Evaluation Set (v3.0.0, mock)**: `20` cases (`10 ANSWERABLE`, `5 OUT_OF_SCOPE`, `5 EDGE_CASE`).
- **Optimization (mock)**: `v1.0.1` -> `v1.0.3` across `3` iterations; overall score improved `0.7553 -> 0.7836` (`11/20 -> 12/20` passed).
- **Runtime Verification (mock)**: Answered annual leave, sick leave, working hours, and expense reimbursement queries with verified citations; refused individualized legal advice, personal salary, and HR portal SSO actions.

---

## 4. Demonstration 2 — Ship-Spare Parts Assistant

### Synthetic Dataset (`demo_data/ship_spares/`)
- `ship_spares_catalogue.csv` (6 synthetic marine spare parts with part IDs, materials, pressure/temperature ratings, stock status, lead times, and unit prices).
- `supplier_marine_valves_specs.txt` (Nordic Marine Flow Components synthetic specs for `SP-MV-101`, `SP-MV-102`, `SP-PM-301`).
- `supplier_fuel_injector_specs.txt` (Baltic Precision Propulsion Spares synthetic specs for `SP-FI-204`, `SP-FI-205`, `SP-GS-401`).

### Mocked End-to-End Results (`artifacts/ship_spares_assistant/`)
- **Groundability**: `14` requirements (`8` document-supported, `1` unsupported, `1` unconfigured dependency for ERP purchasing, `1` needs clarification, `3` implementable).
- **Evaluation Set (`v3.0.0`, mock)**: `20` cases (`10 ANSWERABLE`, `5 OUT_OF_SCOPE`, `5 EDGE_CASE`), `100.0%` leaf topic coverage.
- **Optimization (mock)**: `v1.0.1 -> v1.0.2` in `1` accepted iteration; overall score `0.8023 -> 0.8083` (`13/20 -> 14/20` passed; `INVALID_CITATION` resolved without regressions).
- **Runtime Examples (mock)**: Answered catalogue/spec/SOLAS compliance questions with verified citations (`contract_valid: true`); refused automated ERP purchase order & live warehouse stock queries (`status: REFUSED`, `refused: true`).

---

## 5. Known Limitations and Unverified Capabilities

- Live Groq API quota is exhausted; Phase 8 optimization, Phase 9 runtime, and full 20-case evaluations for both demonstrations were verified with deterministic/mock providers rather than live Groq inference.
- `ToolRegistry` and `IntegrationRegistry` enforce strict allowlisting, while no live external HR portal or ERP connector is bundled.
- Local SQLite and ChromaDB provide single-node persistence without multi-tenant authentication or role-based access control.
