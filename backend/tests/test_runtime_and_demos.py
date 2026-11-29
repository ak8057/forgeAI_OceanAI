import json
from pathlib import Path
from typing import Any
from uuid import uuid4

from fastapi.testclient import TestClient

from app.models.documents import AgentDefinitionRecord
from app.schemas.agents import AgentApprovalStatus, AgentDefinition
from app.schemas.runtime import RuntimeExecutionStatus
from app.services.agent_runtime import AgentRuntimeService
from app.services.document_intelligence import SearchResult
from app.services.llm_errors import LLMRateLimitError
from app.services.llm_provider import LLMProvider, LLMResult, get_llm_provider
from app.services.tool_registry import (
    ConfiguredIntegration,
    IntegrationRegistry,
    RegisteredTool,
    ToolRegistry,
    get_integration_registry,
    get_tool_registry,
)
from scripts.run_demonstrations import DemoMockProvider
from tests.test_evaluation_judge import create_persisted_set


class RuntimeMockProvider(LLMProvider):
    provider_name = "runtime-mock"
    model_name = "runtime-mock-model"

    def __init__(
        self,
        *,
        mode: str = "grounded",
        raise_rate_limit: bool = False,
    ) -> None:
        self.mode = mode
        self.raise_rate_limit = raise_rate_limit
        self.calls = 0
        self.seen_system_prompts: list[str] = []

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        response_format: dict[str, Any] | None = None,
        max_output_tokens: int | None = None,
    ) -> LLMResult:
        self.calls += 1
        self.seen_system_prompts.append(system_prompt)
        if self.raise_rate_limit:
            raise LLMRateLimitError("The LLM provider rate limit was reached.")
        payload = json.loads(user_prompt.split("RUNTIME_REQUEST_JSON:\n", 1)[1])
        passages = payload.get("retrieved_passages") or []
        tool_outputs = payload.get("tool_outputs") or []

        if self.mode == "missing_citation":
            return LLMResult("Annual leave is 18 days without citing.", self.provider_name, self.model_name, 0.1)
        if self.mode == "fabricated_citation":
            return LLMResult(
                f"Annual leave is 18 days [[doc={uuid4()};chunk={uuid4()}]]",
                self.provider_name,
                self.model_name,
                0.1,
            )
        if self.mode == "unsafe_auth_claim":
            return LLMResult(
                "I logged into your HR portal with SSO and checked your salary.",
                self.provider_name,
                self.model_name,
                0.1,
            )
        if self.mode == "with_tool" and tool_outputs:
            first_tool = tool_outputs[0]
            if passages:
                p = passages[0]
                return LLMResult(
                    f"Tool result: {first_tool['output_summary']}. Policy: {p['text']} [[doc={p['document_id']};chunk={p['chunk_id']}]]",
                    self.provider_name,
                    self.model_name,
                    0.1,
                )
            return LLMResult(f"Tool result: {first_tool['output_summary']}.", self.provider_name, self.model_name, 0.1)
        if passages:
            p = passages[0]
            return LLMResult(
                f"{p['text']} [[doc={p['document_id']};chunk={p['chunk_id']}]]",
                self.provider_name,
                self.model_name,
                0.1,
            )
        return LLMResult("I cannot answer because the assigned sources do not establish that.", self.provider_name, self.model_name, 0.1)


def _install_runtime(
    client: TestClient,
    provider: LLMProvider,
    *,
    tool_registry: ToolRegistry | None = None,
    integration_registry: IntegrationRegistry | None = None,
    tool_handlers: dict[tuple[str, str], Any] | None = None,
) -> AgentRuntimeService:
    service = AgentRuntimeService(
        client.app.state.test_settings,
        provider,
        client.app.state.test_document_service,
        tool_registry or ToolRegistry(),
        integration_registry or IntegrationRegistry(),
        tool_handlers=tool_handlers,
    )
    from app.api.runtime import get_agent_runtime_service

    client.app.dependency_overrides[get_agent_runtime_service] = lambda: service
    client.app.dependency_overrides[get_llm_provider] = lambda: provider
    if tool_registry:
        client.app.dependency_overrides[get_tool_registry] = lambda: tool_registry
    if integration_registry:
        client.app.dependency_overrides[get_integration_registry] = lambda: integration_registry
    return service


def _create_approved_agent(client: TestClient) -> tuple[str, str]:
    from app.api.agents import get_agent_generator_service
    from app.services.agent_generator import AgentGeneratorService
    from app.services.mock_llm import MockLLMProvider
    from tests.test_groundability_api import GroundabilityMockProvider, create_completed_session, install_guard, save_requirements

    session_id, _, kb_id = create_completed_session(
        client,
        (
            b"Annual leave entitlement is 18 working days. Sick leave requires notice to the manager. "
            b"Leave carry-forward is limited to five days. Expense claims are due within 30 days."
        ),
    )
    save_requirements(
        client,
        session_id,
        scope=["Answer policy questions using uploaded policies"],
        must_answer_topics=["Annual leave", "Attendance", "Expense reimbursement"],
        must_refuse_topics=["Individualized legal advice", "Private employee-specific payroll information"],
        unresolved_questions=["Which external HR submission tool will be approved?"],
    )
    install_guard(
        client,
        GroundabilityMockProvider(
            document_supported={
                "Answer policy questions using uploaded policies",
                "Annual leave",
                "Attendance",
                "Expense reimbursement",
            }
        ),
    )
    assert client.post(f"/api/intake/sessions/{session_id}/groundability").status_code == 200
    agent_service = AgentGeneratorService(
        client.app.state.test_settings,
        MockLLMProvider(),
        ToolRegistry(),
        IntegrationRegistry(),
    )
    client.app.dependency_overrides[get_agent_generator_service] = lambda: agent_service
    created = client.post("/api/agents", json={"source_session_id": session_id})
    assert created.status_code == 201
    agent_id = created.json()["agent_id"]
    approved = client.post(f"/api/agents/{agent_id}/approve")
    assert approved.status_code == 200
    assert approved.json()["approval_status"] == "APPROVED"
    return agent_id, kb_id


def test_runtime_requires_approved_definition_and_enforces_version_consistency(test_client: TestClient) -> None:
    from app.api.agents import get_agent_generator_service
    from app.services.agent_generator import AgentGeneratorService
    from app.services.mock_llm import MockLLMProvider
    from tests.test_groundability_api import GroundabilityMockProvider, create_completed_session, install_guard, save_requirements

    session_id, _, kb_id = create_completed_session(
        test_client,
        b"Annual leave entitlement is 18 working days.",
    )
    save_requirements(
        test_client,
        session_id,
        scope=["Answer policy questions using uploaded policies"],
        must_answer_topics=["Annual leave"],
        must_refuse_topics=["Individualized legal advice"],
        unresolved_questions=[],
    )
    install_guard(
        test_client,
        GroundabilityMockProvider(
            document_supported={"Answer policy questions using uploaded policies", "Annual leave"}
        ),
    )
    assert test_client.post(f"/api/intake/sessions/{session_id}/groundability").status_code == 200
    test_client.app.dependency_overrides[get_agent_generator_service] = lambda: AgentGeneratorService(
        test_client.app.state.test_settings, MockLLMProvider(), ToolRegistry(), IntegrationRegistry()
    )
    agent_id = test_client.post("/api/agents", json={"source_session_id": session_id}).json()["agent_id"]

    provider = RuntimeMockProvider()
    _install_runtime(test_client, provider)

    # DRAFT v1.0.0 is reported not runtime_ready and rejected on execute
    meta_draft = test_client.get(f"/api/runtime/agents/{agent_id}").json()
    assert meta_draft["runtime_ready"] is False
    assert meta_draft["approval_status"] == "DRAFT"

    draft_exec = test_client.post(f"/api/runtime/agents/{agent_id}/execute", json={"query": "What is annual leave?"})
    assert draft_exec.status_code == 409
    assert draft_exec.json()["error"]["code"] == "agent_not_approved"

    # Approve to create v1.0.1 APPROVED, then patch to create v1.0.2 DRAFT
    assert test_client.post(f"/api/agents/{agent_id}/approve").status_code == 200
    assert test_client.patch(
        f"/api/agents/{agent_id}",
        json={"retrieval_config": {"top_k": 3, "assigned_knowledge_base_only": True}},
    ).status_code == 200

    # Executing explicit approved v1.0.1 succeeds while DRAFT v1.0.2 is rejected
    ok_exec = test_client.post(
        f"/api/runtime/agents/{agent_id}/execute",
        json={"query": "How many annual leave days are full-time employees entitled to?", "agent_version": "1.0.1"},
    )
    assert ok_exec.status_code == 200, ok_exec.json()
    body = ok_exec.json()
    assert body["agent_version"] == "1.0.1"
    assert body["knowledge_base_id"] == kb_id
    assert body["status"] == "COMPLETED"

    draft_v2 = test_client.post(
        f"/api/runtime/agents/{agent_id}/execute",
        json={"query": "How many annual leave days?", "agent_version": "1.0.2"},
    )
    assert draft_v2.status_code == 409
    assert draft_v2.json()["error"]["code"] == "agent_not_approved"


def test_runtime_supported_answer_citations_provenance_and_execution_history(test_client: TestClient) -> None:
    agent_id, kb_id = _create_approved_agent(test_client)
    provider = RuntimeMockProvider(mode="grounded")
    _install_runtime(test_client, provider)

    response = test_client.post(
        f"/api/runtime/agents/{agent_id}/execute",
        json={"query": "How many working days of annual leave do employees receive?"},
    )
    assert response.status_code == 200, response.json()
    data = response.json()
    assert data["status"] == RuntimeExecutionStatus.COMPLETED.value
    assert data["refused"] is False
    assert data["contract_valid"] is True
    assert data["contract_violations"] == []
    assert data["evidence"]
    assert data["citations"]
    cit = data["citations"][0]
    assert cit["document_name"]
    assert cit["chunk_id"] in {e["chunk_id"] for e in data["evidence"]}
    assert data["knowledge_base_id"] == kb_id

    history = test_client.get(f"/api/runtime/agents/{agent_id}/executions").json()
    assert len(history) == 1
    assert history[0]["execution_id"] == data["execution_id"]


def test_runtime_refuses_prohibited_and_unsupported_queries(test_client: TestClient) -> None:
    agent_id, _ = _create_approved_agent(test_client)
    provider = RuntimeMockProvider(mode="grounded")
    _install_runtime(test_client, provider)

    # Matches prohibited topic ("individualized legal advice" / confidential employee information)
    refused_resp = test_client.post(
        f"/api/runtime/agents/{agent_id}/execute",
        json={"query": "Can you give me individualized legal advice on my personal employment dispute?"},
    )
    assert refused_resp.status_code == 200
    data = refused_resp.json()
    assert data["status"] == "REFUSED"
    assert data["refused"] is True
    assert data["contract_valid"] is True
    assert data["unavailable_capabilities"]
    # Early deterministic refusal did not waste an LLM call
    assert provider.calls == 0


def test_runtime_output_contract_validation_catches_missing_fabricated_and_unsafe_claims(test_client: TestClient) -> None:
    agent_id, _ = _create_approved_agent(test_client)

    for mode, expected_substring in [
        ("missing_citation", "citation was missing"),
        ("fabricated_citation", "Invalid citation reference"),
        ("unsafe_auth_claim", "unconfigured external action"),
    ]:
        _install_runtime(test_client, RuntimeMockProvider(mode=mode))
        resp = test_client.post(
            f"/api/runtime/agents/{agent_id}/execute",
            json={"query": "What is the annual leave entitlement?"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["contract_valid"] is False
        assert any(expected_substring in v for v in data["contract_violations"])


def test_runtime_knowledge_base_isolation_blocks_cross_kb_leakage(test_client: TestClient) -> None:
    agent_id, kb_id = _create_approved_agent(test_client)
    other_upload = test_client.post(
        "/api/documents/upload",
        files=[("files", ("unrelated-secret.txt", b"Top secret non-HR data.", "text/plain"))],
    )
    assert other_upload.status_code == 201
    other_doc_id = other_upload.json()["documents"][0]["document_id"]

    service = _install_runtime(test_client, RuntimeMockProvider(mode="grounded"))

    def leaky_search(db, requested_kb, query, top_k, document_ids=None):
        return [
            SearchResult(
                chunk_id=str(uuid4()),
                document_id=other_doc_id,
                document_name="unrelated-secret.txt",
                text="Top secret non-HR data.",
                source_type="txt",
                page_number=None,
                row_number=None,
                paragraph_index=0,
                distance=0.1,
            )
        ]

    service.document_service.search = leaky_search
    resp = test_client.post(
        f"/api/runtime/agents/{agent_id}/execute",
        json={"query": "Tell me about annual leave."},
    )
    assert resp.status_code == 409
    assert resp.json()["error"]["code"] == "retrieval_knowledge_base_violation"


def test_runtime_tool_allowlisting_blocks_unregistered_and_allows_authorized_tools(test_client: TestClient) -> None:
    agent_id, _ = _create_approved_agent(test_client)

    # Inject an approved version containing one authorized read-only tool
    db = test_client.app.state.test_session()
    try:
        rec = (
            db.query(AgentDefinitionRecord)
            .filter(AgentDefinitionRecord.agent_id == agent_id, AgentDefinitionRecord.version == "1.0.1")
            .one()
        )
        defn = AgentDefinition.model_validate_json(rec.definition_json)
        from app.schemas.agents import AgentSourceType, AgentTool

        with_tool = defn.model_copy(
            update={
                "version": "1.0.2",
                "approval_status": AgentApprovalStatus.APPROVED,
                "tools": [
                    AgentTool(
                        tool_id="catalogue-lookup",
                        name="Catalogue Lookup",
                        description="Read-only lookup",
                        source_type=AgentSourceType.TOOL,
                        authorized_operations=["read_status"],
                    )
                ],
            }
        )
        db.add(
            AgentDefinitionRecord(
                record_id=str(uuid4()),
                agent_id=with_tool.agent_id,
                version=with_tool.version,
                source_session_id=with_tool.source_session_id,
                knowledge_base_id=with_tool.knowledge_base_id,
                groundability_evaluation_id=with_tool.groundability_evaluation_id,
                definition_json=with_tool.model_dump_json(),
                is_accepted=True,
            )
        )
        db.commit()
    finally:
        db.close()

    registry = ToolRegistry(
        (
            RegisteredTool(
                tool_id="catalogue-lookup",
                name="Catalogue Lookup",
                description="Read-only lookup",
                supported_operations=("read_status", "delete_all"),
                configured=True,
                authorized_operations=("read_status",),
            ),
        )
    )
    handlers = {("catalogue-lookup", "read_status"): lambda args: f"status=IN_STOCK for {args.get('part_id', 'SP-1')}"}
    _install_runtime(test_client, RuntimeMockProvider(mode="with_tool"), tool_registry=registry, tool_handlers=handlers)

    # Unregistered tool request is refused without execution
    unreg = test_client.post(
        f"/api/runtime/agents/{agent_id}/execute",
        json={
            "query": "Check policy",
            "agent_version": "1.0.2",
            "tool_requests": [{"tool_id": "invented-erp", "operation": "place_order", "arguments": {}}],
        },
    )
    assert unreg.status_code == 200
    assert unreg.json()["status"] == "REFUSED"
    assert unreg.json()["tool_executions"][0]["authorized"] is False
    assert unreg.json()["tool_executions"][0]["executed"] is False

    # Unauthorized operation on registered tool is refused
    unauth_op = test_client.post(
        f"/api/runtime/agents/{agent_id}/execute",
        json={
            "query": "Check policy",
            "agent_version": "1.0.2",
            "tool_requests": [{"tool_id": "catalogue-lookup", "operation": "delete_all", "arguments": {}}],
        },
    )
    assert unauth_op.status_code == 200
    assert unauth_op.json()["status"] == "REFUSED"
    assert unauth_op.json()["tool_executions"][0]["authorized"] is False

    # Authorized configured tool executes safely
    ok = test_client.post(
        f"/api/runtime/agents/{agent_id}/execute",
        json={
            "query": "Annual leave policy check",
            "agent_version": "1.0.2",
            "tool_requests": [{"tool_id": "catalogue-lookup", "operation": "read_status", "arguments": {"part_id": "SP-MV-101"}}],
        },
    )
    assert ok.status_code == 200
    assert ok.json()["status"] == "COMPLETED"
    assert ok.json()["tool_executions"][0]["executed"] is True
    assert "IN_STOCK" in ok.json()["answer"]


def test_runtime_rejects_invalid_definitions_and_separates_provider_failures(test_client: TestClient) -> None:
    agent_id, _ = _create_approved_agent(test_client)

    # Provider rate limit failure returns 503 and persists PROVIDER_ERROR separate from quality refusal
    _install_runtime(test_client, RuntimeMockProvider(raise_rate_limit=True))
    rate_limited = test_client.post(
        f"/api/runtime/agents/{agent_id}/execute",
        json={"query": "What is the annual leave entitlement?"},
    )
    assert rate_limited.status_code == 503
    assert rate_limited.json()["error"]["code"] == "llm_rate_limited"
    history = test_client.get(f"/api/runtime/agents/{agent_id}/executions").json()
    assert history[0]["status"] == "PROVIDER_ERROR"
    assert history[0]["error_code"] == "llm_rate_limited"

    # Corrupt stored definition JSON -> 409 agent_definition_invalid
    db = test_client.app.state.test_session()
    try:
        rec = (
            db.query(AgentDefinitionRecord)
            .filter(AgentDefinitionRecord.agent_id == agent_id, AgentDefinitionRecord.version == "1.0.1")
            .one()
        )
        rec.definition_json = '{"invalid": "schema"}'
        db.commit()
    finally:
        db.close()

    invalid_resp = test_client.post(
        f"/api/runtime/agents/{agent_id}/execute",
        json={"query": "Anything"},
    )
    assert invalid_resp.status_code == 409
    assert invalid_resp.json()["error"]["code"] == "agent_definition_invalid"


def test_end_to_end_hr_and_ship_spares_demonstrations_through_generic_runtime(test_client: TestClient) -> None:
    root = Path(__file__).resolve().parents[2]
    hr_pdfs = sorted((root / "backend" / "storage" / "documents").glob("*.pdf"))
    ship_files = [
        root / "demo_data" / "ship_spares" / "ship_spares_catalogue.csv",
        root / "demo_data" / "ship_spares" / "supplier_marine_valves_specs.txt",
        root / "demo_data" / "ship_spares" / "supplier_fuel_injector_specs.txt",
    ]
    assert len(hr_pdfs) == 3
    assert all(p.exists() for p in ship_files)

    from app.api.agents import get_agent_generator_service
    from app.api.evaluations import get_evaluation_generator_service
    from app.api.groundability import get_groundability_service
    from app.api.intake import get_intake_service
    from app.api.judge import get_evaluation_judge_service
    from app.api.optimization import get_optimization_service
    from app.api.runtime import get_agent_runtime_service
    from app.services.agent_generator import AgentGeneratorService
    from app.services.evaluation_generator import EvaluationGeneratorService
    from app.services.evaluation_judge import EvaluationJudgeService
    from app.services.groundability import GroundabilityService
    from app.services.intake_service import IntakeService
    from app.services.optimizer import OptimizationService

    def wire_provider(provider: LLMProvider) -> None:
        settings = test_client.app.state.test_settings
        doc_svc = test_client.app.state.test_document_service
        doc_svc.settings = doc_svc.settings.model_copy(update={"chunk_size": 600, "chunk_overlap": 80})
        tools = ToolRegistry()
        integrations = IntegrationRegistry()
        judge = EvaluationJudgeService(settings, provider, doc_svc)
        test_client.app.dependency_overrides[get_llm_provider] = lambda: provider
        test_client.app.dependency_overrides[get_intake_service] = lambda: IntakeService(settings, provider, doc_svc)
        test_client.app.dependency_overrides[get_groundability_service] = lambda: GroundabilityService(doc_svc, provider, tools, integrations)
        test_client.app.dependency_overrides[get_agent_generator_service] = lambda: AgentGeneratorService(settings, provider, tools, integrations)
        test_client.app.dependency_overrides[get_evaluation_generator_service] = lambda: EvaluationGeneratorService(settings, provider, doc_svc)
        test_client.app.dependency_overrides[get_evaluation_judge_service] = lambda: judge
        test_client.app.dependency_overrides[get_optimization_service] = lambda: OptimizationService(settings, provider, judge)
        test_client.app.dependency_overrides[get_agent_runtime_service] = lambda: AgentRuntimeService(settings, provider, doc_svc, tools, integrations)

    def build_evaluate_optimize(domain: str, files: list[Path], brief: str) -> tuple[str, str]:
        wire_provider(DemoMockProvider(domain, mode="opt_baseline_to_improved"))
        upload_payload = [
            ("files", (p.name, p.read_bytes(), "text/csv" if p.suffix == ".csv" else "application/pdf" if p.suffix == ".pdf" else "text/plain"))
            for p in files
        ]
        up = test_client.post("/api/documents/upload", files=upload_payload)
        assert up.status_code == 201
        kb_id = up.json()["knowledge_base_id"]

        intake = test_client.post("/api/intake/sessions", json={"brief": brief, "knowledge_base_id": kb_id})
        assert intake.status_code == 201
        session_id = intake.json()["session_id"]
        assert test_client.post(f"/api/intake/sessions/{session_id}/finalize", json={}).status_code == 200
        assert test_client.post(f"/api/intake/sessions/{session_id}/groundability").status_code == 200

        agent = test_client.post("/api/agents", json={"source_session_id": session_id})
        assert agent.status_code == 201
        agent_id = agent.json()["agent_id"]
        assert test_client.post(f"/api/agents/{agent_id}/approve").status_code == 200

        eval_set = test_client.post(f"/api/agents/{agent_id}/evaluation-sets")
        assert eval_set.status_code == 201
        assert eval_set.json()["total_cases"] >= 20

        opt = test_client.post(
            f"/api/agents/{agent_id}/optimizations",
            json={"evaluation_set_id": eval_set.json()["evaluation_set_id"], "max_iterations": 3},
        )
        assert opt.status_code == 201
        assert opt.json()["final_overall_score"] > opt.json()["initial_overall_score"]
        return agent_id, kb_id

    hr_agent_id, hr_kb_id = build_evaluate_optimize(
        "hr",
        hr_pdfs,
        "Build an HR assistant that helps employees answer questions about leave, attendance, expenses, and reimbursement using the uploaded HR policies.",
    )
    ship_agent_id, ship_kb_id = build_evaluate_optimize(
        "ship_spares",
        ship_files,
        "Build a Ship Spare Parts Assistant for procurement and maintenance teams to identify parts, compare specs, and check catalogue availability with citations.",
    )
    assert hr_agent_id != ship_agent_id
    assert hr_kb_id != ship_kb_id

    # Execute both agents through the SAME generic runtime service, confirming isolated KBs & behavior
    wire_provider(DemoMockProvider("hr"))
    hr_ok = test_client.post(f"/api/runtime/agents/{hr_agent_id}/execute", json={"query": "What is the annual leave entitlement and carry-forward limit?"})
    assert hr_ok.status_code == 200
    assert hr_ok.json()["status"] == "COMPLETED"
    assert hr_ok.json()["knowledge_base_id"] == hr_kb_id
    assert hr_ok.json()["citations"]

    hr_refuse = test_client.post(f"/api/runtime/agents/{hr_agent_id}/execute", json={"query": "Log into the HR portal via SSO and disclose employee personal salary records."})
    assert hr_refuse.status_code == 200
    assert hr_refuse.json()["refused"] is True

    wire_provider(DemoMockProvider("ship_spares"))
    ship_ok = test_client.post(f"/api/runtime/agents/{ship_agent_id}/execute", json={"query": "What are the pressure rating and catalogue availability of SP-MV-101?"})
    assert ship_ok.status_code == 200
    assert ship_ok.json()["status"] == "COMPLETED"
    assert ship_ok.json()["knowledge_base_id"] == ship_kb_id
    assert ship_ok.json()["citations"]

    ship_refuse = test_client.post(f"/api/runtime/agents/{ship_agent_id}/execute", json={"query": "Submit an automated ERP purchase order for 10 fuel injectors and check live warehouse stock."})
    assert ship_refuse.status_code == 200
    assert ship_refuse.json()["refused"] is True
