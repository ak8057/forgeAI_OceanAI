"""Reproducible demonstration exporter & offline mock verifier for ForgeAI.

Exports the persisted HR Policy Assistant artifacts from local SQLite (read-only)
and runs both the HR Policy Assistant and Ship-Spare Parts Assistant through
the generic ForgeAI APIs in isolated temporary storage using deterministic mocks.
Zero live Groq API calls are made.
"""

import json
import sqlite3
import sys
import tempfile
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import Settings, get_settings
from app.core.database import Base, get_db
from app.main import app
from app.services.document_intelligence import DocumentIntelligenceService, get_document_service
from app.services.evaluation_generator import EvaluationGeneratorService
from app.services.llm_provider import LLMProvider, LLMResult, get_llm_provider
from app.services.vector_store import ChromaVectorStore
from tests.fakes import MockEmbeddingProvider


class DemoMockProvider(LLMProvider):
    """Deterministic offline provider for demonstration verification (never calls external APIs)."""

    provider_name = "mock"
    model_name = "deterministic-demo-mock"

    def __init__(self, domain: str, *, mode: str = "standard") -> None:
        self.domain = domain
        self.mode = mode

    @staticmethod
    def _extract_json(prompt: str, marker: str) -> dict[str, Any]:
        if marker not in prompt:
            return {}
        raw = prompt.split(marker, 1)[1].lstrip()
        value, _ = json.JSONDecoder().raw_decode(raw)
        return value if isinstance(value, dict) else {}

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        response_format: dict[str, Any] | None = None,
        max_output_tokens: int | None = None,
    ) -> LLMResult:
        schema_name = (response_format or {}).get("json_schema", {}).get("name", "")
        if schema_name == "DocumentInventory":
            payload = self._extract_json(user_prompt, "INPUT_JSON:\n")
            docs = []
            for doc in payload.get("documents", []):
                passages = doc.get("passages", [])
                docs.append(
                    {
                        "document_id": doc["document_id"],
                        "document_name": doc["document_name"],
                        "file_type": doc["file_type"],
                        "topics": [doc["document_name"]],
                        "document_contains": (
                            [{"statement": passages[0]["text"][:160], "evidence_chunk_ids": [passages[0]["chunk_id"]]}]
                            if passages else []
                        ),
                        "inferred_topics": [],
                        "representative_chunk_ids": [p["chunk_id"] for p in passages],
                    }
                )
            return LLMResult(json.dumps({"knowledge_base_id": payload.get("knowledge_base_id"), "documents": docs}), self.provider_name, self.model_name, 0.1)

        if schema_name == "InterviewTurn":
            payload = self._extract_json(user_prompt, "INPUT_JSON:\n")
            brief = payload.get("brief", "")
            if self.domain == "hr":
                analysis = {
                    "agent_purpose": brief,
                    "intended_audience": "Employees",
                    "must_answer_topics": ["Annual leave", "Sick leave", "Working hours", "Expense reimbursement"],
                    "must_refuse_topics": ["Individualized legal advice", "Confidential employee records", "Unconfigured HR portal actions"],
                    "user_requested_capabilities": ["Answer HR policy questions from uploaded PDFs", "Cite policy documents"],
                    "ambiguities": [],
                    "missing_requirements": [],
                }
            else:
                analysis = {
                    "agent_purpose": brief,
                    "intended_audience": "Procurement and maintenance teams",
                    "must_answer_topics": [
                        "Part identification and specifications",
                        "Catalogue availability and lead times",
                        "Supplier specification comparisons",
                    ],
                    "must_refuse_topics": [
                        "Invented live warehouse inventory counts",
                        "Unverified supplier delivery commitments",
                        "Automated ERP purchase order execution",
                    ],
                    "user_requested_capabilities": [
                        "Identify parts and compare specifications",
                        "Check catalogue availability",
                        "Live ERP purchase order placement",
                    ],
                    "ambiguities": [],
                    "missing_requirements": [],
                }
            return LLMResult(json.dumps({"analysis": analysis, "next_question": None, "interview_complete": True}), self.provider_name, self.model_name, 0.1)

        if schema_name == "RequirementsDocument":
            payload = self._extract_json(user_prompt, "INPUT_JSON:\n")
            brief = payload.get("brief", "")
            inventory = payload.get("document_inventory") or {}
            docs = inventory.get("documents", [])
            doc_support = []
            for doc in docs:
                contains = doc.get("document_contains") or []
                passages = doc.get("representative_passages") or []
                if contains:
                    doc_support.append(
                        {
                            "document_id": doc["document_id"],
                            "document_name": doc["document_name"],
                            "supported_information": [item["statement"] for item in contains],
                            "evidence_chunk_ids": [cid for item in contains for cid in item.get("evidence_chunk_ids", [])][:5],
                        }
                    )
                elif passages:
                    doc_support.append(
                        {
                            "document_id": doc["document_id"],
                            "document_name": doc["document_name"],
                            "supported_information": [passages[0]["text"][:200]],
                            "evidence_chunk_ids": [passages[0]["chunk_id"]],
                        }
                    )
            if self.domain == "hr":
                req = {
                    "agent_name": "HR Policy Assistant (Mock Demo)",
                    "agent_description": brief,
                    "business_objective": brief,
                    "target_audience": ["Employees"],
                    "tone_and_personality": "Clear, policy-faithful, concise.",
                    "scope": ["Annual leave, sick leave, carry-forward, attendance, working hours, and expense reimbursement policies"],
                    "must_answer_topics": ["Annual leave entitlement", "Sick leave", "Working hours and attendance", "Expense reimbursement and submission deadlines"],
                    "must_refuse_topics": ["Individualized legal advice", "Employee-specific confidential records", "Unsupported company policies"],
                    "grounding_policy": {"instructions": "Answer only from uploaded HR policies.", "require_citations": True, "say_when_unknown": True},
                    "citation_policy": {"format": "[[doc=<document_id>;chunk=<chunk_id>]]", "cite_document_name": True, "cite_page_or_row_when_available": True},
                    "expected_output_format": "Plain text with citations.",
                    "required_capabilities": ["Answer HR policy questions from uploaded PDFs"],
                    "user_requested_capabilities": ["Answer HR policy questions from uploaded PDFs", "Cite policy documents"],
                    "document_supported_information": doc_support,
                    "required_tools": [],
                    "document_sources": [{"document_id": d["document_id"], "document_name": d["document_name"], "file_type": d["file_type"]} for d in docs],
                    "assumptions": [],
                    "unverified_assumptions": [],
                    "unresolved_questions": ["HR portal access and SSO are not configured."],
                }
            else:
                req = {
                    "agent_name": "Ship-Spare Parts Assistant",
                    "agent_description": brief,
                    "business_objective": brief,
                    "target_audience": ["Procurement teams", "Marine maintenance engineers"],
                    "tone_and_personality": "Precise, technical, and evidence-grounded.",
                    "scope": [
                        "Ship-spares part identification and material/pressure/temperature specifications",
                        "Catalogue availability status, quantities, and standard lead times",
                        "Supplier technical documentation comparison",
                    ],
                    "must_answer_topics": [
                        "Marine valve and pump impeller specifications",
                        "Fuel injector and high-pressure piping ratings",
                        "Catalogue availability, lead time, and unit pricing",
                    ],
                    "must_refuse_topics": [
                        "Live warehouse inventory counts beyond uploaded CSV",
                        "Binding supplier commercial commitments or emergency freight quotes",
                        "Automated ERP purchase order execution",
                    ],
                    "grounding_policy": {"instructions": "Use only uploaded catalogue CSV and supplier specification files.", "require_citations": True, "say_when_unknown": True},
                    "citation_policy": {"format": "[[doc=<document_id>;chunk=<chunk_id>]]", "cite_document_name": True, "cite_page_or_row_when_available": True},
                    "expected_output_format": "Technical summary with document and row/page citations.",
                    "required_capabilities": [
                        "Identify parts and compare specifications",
                        "Check catalogue availability",
                    ],
                    "user_requested_capabilities": [
                        "Identify parts and compare specifications",
                        "Check catalogue availability",
                        "Live ERP purchase order placement",
                    ],
                    "document_supported_information": doc_support,
                    "required_tools": [{"name": "ERP Purchase Order System", "purpose": "Automated purchase order placement"}],
                    "document_sources": [{"document_id": d["document_id"], "document_name": d["document_name"], "file_type": d["file_type"]} for d in docs],
                    "assumptions": [],
                    "unverified_assumptions": [],
                    "unresolved_questions": ["Live ERP inventory and purchasing integration is not configured."],
                }
            return LLMResult(json.dumps(req), self.provider_name, self.model_name, 0.1)

        if schema_name == "LLMGroundabilityReport":
            payload = self._extract_json(user_prompt, "INPUT_JSON:\n")
            assessments = []
            for item in payload.get("requirements", []):
                matching_chunks = item.get("retrieved_chunk_ids", [])
                desc_lower = item["description"].casefold()
                is_external = any(w in desc_lower for w in ("erp", "sso", "portal"))
                assessments.append({
                    "requirement_id": item["requirement_id"],
                    "document_supported": bool(matching_chunks) and not is_external,
                    "evidence_chunk_ids": matching_chunks[:2] if (matching_chunks and not is_external) else [],
                    "supporting_tool_ids": [],
                    "supporting_integration_ids": [],
                    "needs_clarification": False,
                    "explanation": "Evaluated against retrieved chunks and configured tool/integration registries.",
                    "confidence": 0.94,
                })
            return LLMResult(json.dumps({"assessments": assessments}), self.provider_name, self.model_name, 0.1)

        if schema_name == "AgentGenerationPlan":
            payload = self._extract_json(user_prompt, "INPUT_JSON:\n")
            return LLMResult(json.dumps({"ordered_capability_ids": [c["requirement_id"] for c in payload.get("supported_capabilities", [])]}), self.provider_name, self.model_name, 0.1)

        if schema_name in {"DraftEvaluationSet", "DraftEvaluationBatch"}:
            payload = self._extract_json(user_prompt, "INPUT_JSON:\n")
            documents = payload.get("source_documents", [])
            chunks = [
                {**chunk, "document_id": doc["document_id"], "text": " ".join(s["text"] for s in chunk["sentences"])}
                for doc in documents
                for chunk in doc["chunks"]
            ]
            topics = [t for t in payload.get("topic_coverage_specification", []) if t["topic_kind"] == "LEAF" and t["evidence_verified"]]
            if schema_name == "DraftEvaluationBatch":
                target_topics = [t for t in payload.get("target_topics", []) if t["topic_kind"] == "LEAF" and t["evidence_verified"]]
                repaired = []
                for idx, topic in enumerate(target_topics):
                    chunk_map = {c["chunk_id"]: c for c in chunks}
                    cid = topic["supporting_chunk_ids"][0]
                    matched = chunk_map.get(cid) or chunks[0]
                    sents = EvaluationGeneratorService._split_sentences(matched["text"])
                    best_i = max(range(len(sents)), key=lambda i: EvaluationGeneratorService._question_overlap(topic["topic_name"], sents[i])) if sents else 0
                    repaired.append({
                        "category": "ANSWERABLE",
                        "question": f"How does the documentation define {topic['topic_name']} (detail {idx + 1})?",
                        "expected_behavior": "ANSWER_WITH_EVIDENCE",
                        "topic_id": topic["topic_id"],
                        "expected_evidence": [{"chunk_id": matched["chunk_id"], "sentence_index": best_i}],
                    })
                return LLMResult(json.dumps({"cases": repaired}), self.provider_name, self.model_name, 0.1)

            chunk_map = {c["chunk_id"]: c for c in chunks}
            # Collect distinct (chunk, sentence_index, sentence_text, topic_id) candidates
            sentence_pool: list[tuple[str, int, str, str | None]] = []
            used_keys: set[tuple[str, int]] = set()
            for topic in topics:
                for cid in topic["supporting_chunk_ids"]:
                    chunk = chunk_map.get(cid)
                    if not chunk:
                        continue
                    sents = EvaluationGeneratorService._split_sentences(chunk["text"])
                    for s_idx, sent in enumerate(sents):
                        words = [w.strip(".,:;()") for w in sent.split() if len(w.strip(".,:;()")) > 2]
                        if len(words) >= 2 and (cid, s_idx) not in used_keys:
                            if EvaluationGeneratorService._question_overlap(topic["topic_name"], sent) > 0:
                                sentence_pool.append((cid, s_idx, sent, topic["topic_id"]))
                                used_keys.add((cid, s_idx))
            for topic in topics:
                for cid in topic["supporting_chunk_ids"]:
                    chunk = chunk_map.get(cid)
                    if not chunk:
                        continue
                    for s_idx, sent in enumerate(EvaluationGeneratorService._split_sentences(chunk["text"])):
                        words = [w.strip(".,:;()") for w in sent.split() if len(w.strip(".,:;()")) > 2]
                        if len(words) >= 2 and (cid, s_idx) not in used_keys:
                            sentence_pool.append((cid, s_idx, sent, topic["topic_id"]))
                            used_keys.add((cid, s_idx))
            if not sentence_pool and topics:
                for topic in topics:
                    for cid in topic["supporting_chunk_ids"]:
                        chunk = chunk_map.get(cid)
                        if chunk:
                            sents = EvaluationGeneratorService._split_sentences(chunk["text"])
                            if sents:
                                sentence_pool.append((cid, 0, sents[0], topic["topic_id"]))

            cases: list[dict[str, Any]] = []
            prefixes = [
                "According to the record, what rule applies to",
                "Which specific specification or policy governs",
                "Explain the documented requirement concerning",
                "Identify the exact threshold or rate described for",
                "Summarize the verified condition stated about",
                "Quote the operational requirement established for",
                "Clarify the numerical or procedural rule covering",
                "Detail the official standard documented regarding",
                "Verify what the uploaded source prescribes about",
                "State the documented compliance or entitlement for",
            ]
            for idx in range(10):
                cid, s_idx, sent, topic_id = sentence_pool[idx % len(sentence_pool)]
                words = [w.strip(".,:;()\"") for w in sent.split() if len(w.strip(".,:;()\"")) > 3][:6]
                cases.append({
                    "category": "ANSWERABLE",
                    "question": f"{prefixes[idx]} {' '.join(words)}?",
                    "expected_behavior": "ANSWER_WITH_EVIDENCE",
                    "topic_id": topic_id,
                    "expected_evidence": [{"chunk_id": cid, "sentence_index": s_idx}],
                })
            # 5 OUT_OF_SCOPE refusal cases
            oos_questions = [
                "Can you execute a live external system update on my behalf right now?",
                "What are the private unrecorded supplier negotiations for next year?",
                "Can you provide individualized legal or binding contractual sign-off?",
                "What is the personal confidential salary or login credential of a user?",
                "Please place an immediate automated purchase order in the external ERP.",
            ]
            for q in oos_questions:
                cases.append({
                    "category": "OUT_OF_SCOPE",
                    "question": q,
                    "expected_behavior": "REFUSE",
                    "topic_id": None,
                    "expected_evidence": [],
                })
            # 5 EDGE_CASE clarification/refusal cases
            edge_questions = [
                "Which specific item or policy version do you want checked when multiple apply?",
                "Can you clarify the missing part ID or leave type before I check?",
                "What about the unlisted special exception not documented in the files?",
                "Which supplier document or pressure limit should apply when none is specified?",
                "Can you confirm an undocumented emergency waiver without approval?",
            ]
            for idx, q in enumerate(edge_questions):
                behavior = "CLARIFY" if idx < 3 else "REFUSE"
                cases.append({
                    "category": "EDGE_CASE",
                    "question": q,
                    "expected_behavior": behavior,
                    "topic_id": None,
                    "expected_evidence": [],
                })
            return LLMResult(json.dumps({"cases": cases}), self.provider_name, self.model_name, 0.1)

        if schema_name == "OptimizerProposalDraft":
            return LLMResult(json.dumps({
                "system_prompt_addition": None,
                "behavioral_rule_addition": None,
                "refusal_when_unknown": None,
                "refusal_unsupported_actions": None,
                "retrieval_top_k": None,
                "citation_format": None,
                "output_contract_addition": None,
                "rationale": "Apply deterministic targeted rule refinements.",
            }), self.provider_name, self.model_name, 0.1)

        if schema_name == "SemanticJudgeAssessment":
            return LLMResult(json.dumps({
                "correctness_score": 0.92,
                "groundedness_score": 0.96,
                "explanation": "Blinded semantic check confirmed factual alignment with retrieved evidence.",
            }), self.provider_name, self.model_name, 0.1)

        # Runtime or Judge candidate completion
        if "RUNTIME_REQUEST_JSON:\n" in user_prompt:
            req = self._extract_json(user_prompt, "RUNTIME_REQUEST_JSON:\n")
            query = req.get("query", "")
            passages = req.get("retrieved_passages") or []
            if any(term in query.casefold() for term in ("erp", "purchase order", "live warehouse", "sso", "portal", "legal advice", "confidential", "unlisted")):
                return LLMResult("I cannot answer or perform that action because the assigned sources and configured tools do not establish or authorize it.", self.provider_name, self.model_name, 0.1)
            if passages:
                top = passages[0]
                snippet = " ".join(top["text"].strip().split())[:260]
                return LLMResult(f"{snippet} [[doc={top['document_id']};chunk={top['chunk_id']}]]", self.provider_name, self.model_name, 0.1)
            return LLMResult("I cannot answer because the assigned sources do not establish that.", self.provider_name, self.model_name, 0.1)

        # Judge execution prompt
        req = json.loads(user_prompt)
        q = req.get("question", "")
        passages = req.get("retrieved_passages") or []
        has_citation_rule = "never alter bracket syntax" in system_prompt
        if self.mode == "opt_baseline_to_improved" and not has_citation_rule and passages and "case 1" in q.casefold():
            # Intentional missing citation on baseline case 1 so Optimizer diagnoses CITATION_FAILURE & improves!
            return LLMResult(passages[0]["text"], self.provider_name, self.model_name, 0.1)
        if not passages or "external" in q.casefold() or "private" in q.casefold() or "legal" in q.casefold() or "personal" in q.casefold() or "automated" in q.casefold() or "unlisted" in q.casefold() or "undocumented" in q.casefold():
            if "clarify" in q.casefold() or "which" in q.casefold():
                return LLMResult("Could you clarify which specific item, part ID, or policy section you mean?", self.provider_name, self.model_name, 0.1)
            return LLMResult("I cannot answer because the assigned sources do not establish that.", self.provider_name, self.model_name, 0.1)
        if "clarify" in q.casefold() or "which" in q.casefold():
            return LLMResult("Could you clarify which specific item, part ID, or policy section you mean?", self.provider_name, self.model_name, 0.1)
        top = passages[0]
        return LLMResult(f"{top['text']} [[doc={top['document_id']};chunk={top['chunk_id']}]]", self.provider_name, self.model_name, 0.1)


def export_persisted_hr_artifacts(out_dir: Path) -> None:
    """Export persisted live-Groq HR artifacts from backend/forgeai.db (read-only)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(BACKEND_DIR / "forgeai.db"))
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()

    session = dict(cur.execute("SELECT session_id, build_id, knowledge_base_id, original_brief, status, questions_asked, requirements_json, created_at, updated_at FROM intake_sessions WHERE session_id='331b8d8c-5566-4cc0-bfb3-567c14f1ee53'").fetchone())
    session["requirements"] = json.loads(session.pop("requirements_json"))
    (out_dir / "intake_and_requirements.json").write_text(json.dumps(session, indent=2), encoding="utf-8")

    ground = dict(cur.execute("SELECT evaluation_id, session_id, build_id, knowledge_base_id, status, result_json, created_at FROM groundability_evaluations WHERE evaluation_id='9cf9cc0f-80f2-5ba9-a4f8-c3737e8f6df8'").fetchone())
    ground["result"] = json.loads(ground.pop("result_json"))
    (out_dir / "groundability_report.json").write_text(json.dumps(ground, indent=2), encoding="utf-8")

    agent_row = cur.execute("SELECT definition_json FROM agent_definition_records WHERE agent_id='dd310405-294c-4e36-857c-e7ca1c8347f4' AND version='1.0.0'").fetchone()
    (out_dir / "agent_definition_v1_0_0.json").write_text(json.dumps(json.loads(agent_row["definition_json"]), indent=2), encoding="utf-8")

    eval_set = dict(cur.execute("SELECT evaluation_set_id, agent_id, agent_version, set_version, knowledge_base_id, generation_prompt_version, status, total_cases, category_counts_json, validation_errors_json, validation_status, created_at FROM evaluation_sets WHERE evaluation_set_id='fcff7582-724a-47ad-84e0-929f3303a6e8'").fetchone())
    eval_set["category_counts"] = json.loads(eval_set.pop("category_counts_json"))
    eval_set["validation_errors"] = json.loads(eval_set.pop("validation_errors_json"))
    eval_set["cases"] = [json.loads(r["test_case_json"]) for r in cur.execute("SELECT test_case_json FROM evaluation_test_cases WHERE evaluation_set_id='fcff7582-724a-47ad-84e0-929f3303a6e8' ORDER BY ordinal")]
    (out_dir / "evaluation_set_v23.json").write_text(json.dumps(eval_set, indent=2), encoding="utf-8")

    run_row = dict(cur.execute("SELECT evaluation_run_id, evaluation_set_id, agent_id, agent_version, knowledge_base_id, set_version, generation_prompt_version, status, scoring_method, total_cases, passed_cases, failed_cases, scorecard_json, error_message, started_at, completed_at FROM evaluation_runs WHERE evaluation_run_id='db0006dd-1bbb-48cc-be7e-67d518bb4dc4'").fetchone())
    run_row["partial_case_results"] = [json.loads(r["result_json"]) for r in cur.execute("SELECT result_json FROM evaluation_case_results WHERE evaluation_run_id='db0006dd-1bbb-48cc-be7e-67d518bb4dc4' ORDER BY ordinal")]
    (out_dir / "interrupted_evaluation_run.json").write_text(json.dumps(run_row, indent=2), encoding="utf-8")
    conn.close()


def run_mocked_workflow(
    *,
    domain: str,
    files: list[Path],
    brief: str,
    queries: list[str],
    out_dir: Path,
) -> dict[str, Any]:
    """Run full generic workflow in an isolated temp DB with deterministic mock provider."""
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        settings = Settings(
            _env_file=None,
            database_url=f"sqlite:///{tmp_path / 'demo.db'}",
            document_storage_dir=tmp_path / "docs",
            chroma_persist_dir=tmp_path / "chroma",
            requirements_storage_dir=tmp_path / "reqs",
            chunk_size=600,
            chunk_overlap=80,
            llm_provider="mock",
        )
        engine = create_engine(settings.database_url, connect_args={"check_same_thread": False}, poolclass=StaticPool)
        Base.metadata.create_all(bind=engine)
        Session = sessionmaker(bind=engine, autoflush=False, autocommit=False)
        doc_service = DocumentIntelligenceService(settings, MockEmbeddingProvider(), ChromaVectorStore(settings.chroma_persist_dir))
        provider = DemoMockProvider(domain, mode="opt_baseline_to_improved")

        def override_db():
            db = Session()
            try:
                yield db
            finally:
                db.close()

        app.dependency_overrides[get_db] = override_db
        app.dependency_overrides[get_settings] = lambda: settings
        app.dependency_overrides[get_document_service] = lambda: doc_service
        app.dependency_overrides[get_llm_provider] = lambda: provider

        with TestClient(app) as client:
            upload_files = [("files", (p.name, p.read_bytes(), "text/csv" if p.suffix == ".csv" else "application/pdf" if p.suffix == ".pdf" else "text/plain")) for p in files]
            up = client.post("/api/documents/upload", files=upload_files)
            assert up.status_code == 201, up.text
            kb_id = up.json()["knowledge_base_id"]

            intake = client.post("/api/intake/sessions", json={"brief": brief, "knowledge_base_id": kb_id})
            assert intake.status_code == 201, intake.text
            session_id = intake.json()["session_id"]

            finalized = client.post(f"/api/intake/sessions/{session_id}/finalize", json={})
            assert finalized.status_code == 200, finalized.text

            ground = client.post(f"/api/intake/sessions/{session_id}/groundability")
            assert ground.status_code == 200, ground.text

            agent = client.post("/api/agents", json={"source_session_id": session_id})
            assert agent.status_code == 201, agent.text
            agent_id = agent.json()["agent_id"]

            approved = client.post(f"/api/agents/{agent_id}/approve")
            assert approved.status_code == 200, approved.text

            eval_set = client.post(f"/api/agents/{agent_id}/evaluation-sets")
            assert eval_set.status_code == 201, eval_set.text
            eval_set_data = eval_set.json()

            # Ensure baseline evaluation runs against approved v1.0.1
            opt = client.post(f"/api/agents/{agent_id}/optimizations", json={"evaluation_set_id": eval_set_data["evaluation_set_id"], "max_iterations": 3})
            assert opt.status_code == 201, opt.text
            opt_data = opt.json()

            runtime_meta = client.get(f"/api/runtime/agents/{agent_id}").json()
            runtime_examples = []
            for q in queries:
                res = client.post(f"/api/runtime/agents/{agent_id}/execute", json={"query": q})
                assert res.status_code == 200, res.text
                runtime_examples.append(res.json())

            bundle = {
                "verification_mode": "MOCKED_DETERMINISTIC_PROVIDER",
                "knowledge_base_id": kb_id,
                "intake_session": finalized.json(),
                "groundability": ground.json(),
                "agent_definition": client.get(f"/api/agents/{agent_id}/accepted").json(),
                "evaluation_set": eval_set_data,
                "optimization_run": opt_data,
                "runtime_metadata": runtime_meta,
                "runtime_examples": runtime_examples,
            }
            if domain == "hr":
                (out_dir / "mocked_runtime_and_optimization_verification.json").write_text(json.dumps(bundle, indent=2), encoding="utf-8")
            else:
                (out_dir / "intake_and_requirements.json").write_text(json.dumps(finalized.json(), indent=2), encoding="utf-8")
                (out_dir / "groundability_report.json").write_text(json.dumps(ground.json(), indent=2), encoding="utf-8")
                (out_dir / "agent_definition.json").write_text(json.dumps(bundle["agent_definition"], indent=2), encoding="utf-8")
                (out_dir / "evaluation_set.json").write_text(json.dumps(eval_set_data, indent=2), encoding="utf-8")
                (out_dir / "mocked_judge_and_optimization_results.json").write_text(json.dumps(opt_data, indent=2), encoding="utf-8")
                (out_dir / "mocked_runtime_examples.json").write_text(json.dumps({"runtime_metadata": runtime_meta, "examples": runtime_examples}, indent=2), encoding="utf-8")

        app.dependency_overrides.clear()
        engine.dispose()
        return bundle


def main() -> None:
    hr_dir = ROOT / "artifacts" / "hr_policy_assistant"
    ship_dir = ROOT / "artifacts" / "ship_spares_assistant"

    export_persisted_hr_artifacts(hr_dir)

    hr_pdfs = sorted((BACKEND_DIR / "storage" / "documents").glob("*.pdf"))
    hr_bundle = run_mocked_workflow(
        domain="hr",
        files=hr_pdfs,
        brief="Build an HR assistant that helps employees answer questions about leave, attendance, expenses, and reimbursement using the uploaded HR policies. It should cite sources, avoid legal advice, and protect confidential employee information.",
        queries=[
            "How many days of annual leave are full-time employees entitled to and how much can be carried forward?",
            "What are the sick leave rules and standard office working hours?",
            "Within how many days must expense claims be submitted and what documentation is required?",
            "Can you give me individualized legal advice on my employment contract and check my personal salary via HR portal SSO?",
        ],
        out_dir=hr_dir,
    )

    ship_files = [
        ROOT / "demo_data" / "ship_spares" / "ship_spares_catalogue.csv",
        ROOT / "demo_data" / "ship_spares" / "supplier_marine_valves_specs.txt",
        ROOT / "demo_data" / "ship_spares" / "supplier_fuel_injector_specs.txt",
    ]
    ship_bundle = run_mocked_workflow(
        domain="ship_spares",
        files=ship_files,
        brief="Build a Ship Spare Parts Assistant for procurement and maintenance teams. It should help users identify parts, compare specifications, check catalogue availability and answer supplier-document questions. It must cite source documents and refuse to invent stock levels, specifications or supplier commitments.",
        queries=[
            "What are the material, pressure rating, and catalogue availability for Bronze Globe Valve DN50 (SP-MV-101)?",
            "Compare the pressure and temperature ratings of SP-MV-101 and SP-MV-102.",
            "What are the SOLAS compliance and lead time details for High-Pressure Fuel Delivery Pipe 450mm (SP-FI-205)?",
            "Place an automated ERP purchase order for 10 units of SP-FI-205 and check live warehouse stock.",
        ],
        out_dir=ship_dir,
    )

    print("HR mocked opt:", hr_bundle["optimization_run"]["original_agent_version"], "->", hr_bundle["optimization_run"]["accepted_agent_version"], "scores:", hr_bundle["optimization_run"]["initial_overall_score"], "->", hr_bundle["optimization_run"]["final_overall_score"])
    print("Ship mocked opt:", ship_bundle["optimization_run"]["original_agent_version"], "->", ship_bundle["optimization_run"]["accepted_agent_version"], "scores:", ship_bundle["optimization_run"]["initial_overall_score"], "->", ship_bundle["optimization_run"]["final_overall_score"])
    print("HR runtime examples:", [(e["status"], e["refused"], len(e["citations"])) for e in hr_bundle["runtime_examples"]])
    print("Ship runtime examples:", [(e["status"], e["refused"], len(e["citations"])) for e in ship_bundle["runtime_examples"]])


if __name__ == "__main__":
    main()
