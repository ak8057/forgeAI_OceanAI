import json
from types import SimpleNamespace
from typing import Any

from fastapi.testclient import TestClient

from app.schemas.groundability import GroundabilityClassification
from app.services.document_errors import EmbeddingError
from app.services.groundability import GroundabilityService, _build_candidates
from app.services.llm_provider import LLMProvider, LLMResult
from app.services.tool_registry import (
    ConfiguredIntegration,
    IntegrationRegistry,
    RegisteredTool,
    ToolRegistry,
)
from app.api.groundability import get_groundability_service
from app.services.llm_provider import get_llm_provider


class GroundabilityMockProvider(LLMProvider):
    provider_name = "mock-groundability"
    model_name = "deterministic-groundability"

    def __init__(
        self,
        document_supported: set[str] | None = None,
        tool_supported: set[str] | None = None,
        clarification: set[str] | None = None,
        malformed: bool = False,
    ) -> None:
        self.document_supported = document_supported or set()
        self.tool_supported = tool_supported or set()
        self.clarification = clarification or set()
        self.malformed = malformed
        self.calls = 0
        self.last_chunk_document_ids: set[str] = set()

    @staticmethod
    def _payload(prompt: str) -> dict[str, Any]:
        marker = "INPUT_JSON:\n"
        return json.loads(prompt.rsplit(marker, 1)[1])

    def complete(
        self,
        system_prompt,
        user_prompt,
        response_format=None,
        max_output_tokens=None,
    ) -> LLMResult:
        self.calls += 1
        if self.malformed:
            return LLMResult(
                content="not-json",
                provider=self.provider_name,
                model=self.model_name,
                latency_ms=0.1,
            )
        payload = self._payload(user_prompt)
        self.last_chunk_document_ids = {
            chunk["document_id"] for chunk in payload.get("retrieved_chunks", [])
        }
        tool_ids = [
            tool["tool_id"] for tool in payload.get("registered_tools", [])
        ]
        assessments = []
        for requirement in payload["requirements"]:
            description = requirement["description"]
            matching_chunks = requirement["retrieved_chunk_ids"]
            doc_supported = description in self.document_supported and bool(matching_chunks)
            supporting_tools = tool_ids if description in self.tool_supported else []
            assessments.append(
                {
                    "requirement_id": requirement["requirement_id"],
                    "document_supported": doc_supported,
                    "evidence_chunk_ids": matching_chunks if doc_supported else [],
                    "supporting_tool_ids": supporting_tools,
                    "supporting_integration_ids": [],
                    "needs_clarification": description in self.clarification,
                    "explanation": "Mock assessor finding for a deterministic test.",
                    "confidence": 0.95,
                }
            )
        return LLMResult(
            content=json.dumps({"assessments": assessments}),
            provider=self.provider_name,
            model=self.model_name,
            latency_ms=0.1,
        )


def create_completed_session(
    client: TestClient,
    content: bytes = b"Annual leave entitlement is 18 working days. Standard office hours are 9:30 to 6:00.",
) -> tuple[str, str, str]:
    uploaded = client.post(
        "/api/documents/upload",
        files=[("files", ("policy.txt", content, "text/plain"))],
    )
    assert uploaded.status_code == 201, uploaded.json()
    knowledge_base_id = uploaded.json()["knowledge_base_id"]
    started = client.post(
        "/api/intake/sessions",
        json={
            "brief": "Build an internal assistant for employee policy questions.",
            "knowledge_base_id": knowledge_base_id,
        },
    )
    assert started.status_code == 201, started.json()
    session = started.json()
    finalized = client.post(f"/api/intake/sessions/{session['session_id']}/finalize", json={})
    assert finalized.status_code == 200, finalized.json()
    return session["session_id"], session["build_id"], knowledge_base_id


def save_requirements(
    client: TestClient,
    session_id: str,
    *,
    scope: list[str] | None = None,
    must_answer_topics: list[str] | None = None,
    must_refuse_topics: list[str] | None = None,
    unresolved_questions: list[str] | None = None,
    required_tools: list[dict[str, str]] | None = None,
) -> None:
    current = client.get(f"/api/intake/sessions/{session_id}/requirements")
    assert current.status_code == 200
    requirements = current.json()["requirements"]
    requirements.update(
        {
            "scope": scope if scope is not None else requirements["scope"],
            "must_answer_topics": (
                must_answer_topics if must_answer_topics is not None else requirements["must_answer_topics"]
            ),
            "must_refuse_topics": (
                must_refuse_topics if must_refuse_topics is not None else requirements["must_refuse_topics"]
            ),
            "unresolved_questions": (
                unresolved_questions if unresolved_questions is not None else requirements["unresolved_questions"]
            ),
            "required_tools": required_tools if required_tools is not None else requirements["required_tools"],
        }
    )
    saved = client.post(
        f"/api/intake/sessions/{session_id}/finalize",
        json={"requirements_override": requirements},
    )
    assert saved.status_code == 200, saved.json()


def install_guard(
    client: TestClient,
    provider: GroundabilityMockProvider,
    tools: tuple[RegisteredTool, ...] = (),
    integrations: tuple[ConfiguredIntegration, ...] = (),
    *,
    fail_retrieval: bool = False,
) -> None:
    document_service = client.app.state.test_document_service
    if fail_retrieval:
        base_document_service = document_service

        class BrokenRetrievalService:
            def __getattr__(self, name: str) -> Any:
                return getattr(base_document_service, name)

            def search(self, *args: Any, **kwargs: Any) -> None:
                raise EmbeddingError("Embedding provider failed.")

        document_service = BrokenRetrievalService()
    service = GroundabilityService(
        document_service,
        provider,
        ToolRegistry(tools),
        IntegrationRegistry(integrations),
    )
    client.app.dependency_overrides[get_groundability_service] = lambda: service
    client.app.dependency_overrides[get_llm_provider] = lambda: provider


def classifications(response: dict[str, Any]) -> dict[str, str]:
    return {
        item["requirement_description"]: item["classification"]
        for item in response["requirements"]
    }


def test_document_supported_result_preserves_evidence_provenance(test_client: TestClient) -> None:
    session_id, _, _ = create_completed_session(test_client)
    requirement = "Answer questions about annual leave entitlement"
    save_requirements(test_client, session_id, scope=[requirement])
    provider = GroundabilityMockProvider(document_supported={requirement})
    install_guard(test_client, provider)

    response = test_client.post(f"/api/intake/sessions/{session_id}/groundability")

    assert response.status_code == 200, response.json()
    result = next(
        item for item in response.json()["requirements"]
        if item["requirement_description"] == requirement
    )
    assert result["classification"] == GroundabilityClassification.DOCUMENT_SUPPORTED
    assert result["requirement_type"] == "KNOWLEDGE"
    assert result["evidence_sources"]
    evidence = result["evidence_sources"][0]
    assert evidence["source_type"] == "document"
    assert evidence["source_id"]
    assert evidence["source_name"] == "policy.txt"
    assert evidence["chunk_id"]
    assert evidence["excerpt"]


def test_user_requested_capability_is_evaluated(test_client: TestClient) -> None:
    requirement = "Compare two policies and summarize their differences"
    candidates = _build_candidates(
        SimpleNamespace(build_id="build-1"),
        {"user_requested_capabilities": [requirement]},
    )
    assert len(candidates) == 1
    assert candidates[0].description == requirement
    assert candidates[0].source_fields == ["user_requested_capabilities"]


def test_tool_supported_requirement_uses_only_configured_authorized_tool(test_client: TestClient) -> None:
    session_id, _, _ = create_completed_session(test_client)
    requirement = "Submit a leave request through the leave system"
    save_requirements(test_client, session_id, scope=[requirement])
    tool = RegisteredTool(
        tool_id="leave-submit",
        name="Leave request submission",
        description="Submits employee leave requests to the configured leave system.",
        supported_operations=("submit leave request",),
        configured=True,
        authorized_operations=("submit leave request",),
    )
    provider = GroundabilityMockProvider(tool_supported={requirement})
    install_guard(test_client, provider, tools=(tool,))

    response = test_client.post(f"/api/intake/sessions/{session_id}/groundability")

    assert response.status_code == 200, response.json()
    result = response.json()["requirements"][0]
    assert result["classification"] == GroundabilityClassification.TOOL_SUPPORTED
    assert result["supporting_tool_ids"] == ["leave-submit"]
    assert any(source["source_type"] == "tool" for source in result["evidence_sources"])


def test_requirement_can_be_supported_by_document_and_tool(test_client: TestClient) -> None:
    session_id, _, _ = create_completed_session(test_client)
    requirement = "Use the leave policy and submit a leave request through the leave system"
    save_requirements(test_client, session_id, scope=[requirement])
    tool = RegisteredTool(
        tool_id="leave-submit",
        name="Leave request submission",
        description="Submits employee leave requests.",
        supported_operations=("submit leave request",),
        configured=True,
        authorized_operations=("submit leave request",),
    )
    provider = GroundabilityMockProvider(
        document_supported={requirement},
        tool_supported={requirement},
    )
    install_guard(test_client, provider, tools=(tool,))

    response = test_client.post(f"/api/intake/sessions/{session_id}/groundability")

    assert response.status_code == 200, response.json()
    result = response.json()["requirements"][0]
    assert result["classification"] == GroundabilityClassification.DOCUMENT_AND_TOOL_SUPPORTED
    assert {source["source_type"] for source in result["evidence_sources"]} == {"document", "tool"}


def test_irrelevant_retrieved_chunks_do_not_count_as_support(test_client: TestClient) -> None:
    session_id, _, _ = create_completed_session(test_client, b"The office serves tea at 3 PM.")
    requirement = "Answer annual leave entitlement questions"
    save_requirements(test_client, session_id, scope=[requirement])
    provider = GroundabilityMockProvider()
    install_guard(test_client, provider)

    response = test_client.post(f"/api/intake/sessions/{session_id}/groundability")

    assert response.status_code == 200, response.json()
    result = response.json()["requirements"][0]
    assert result["classification"] == GroundabilityClassification.UNSUPPORTED
    assert result["requirement_type"] == "KNOWLEDGE"
    assert result["evidence_type"] == "NONE"
    assert result["evidence_sources"] == []


def test_behavioral_requirement_without_document_evidence_is_implementable(test_client: TestClient) -> None:
    session_id, _, _ = create_completed_session(test_client)
    requirement = "Refuse requests for individualized legal advice"
    save_requirements(test_client, session_id, scope=[requirement])
    provider = GroundabilityMockProvider()
    install_guard(test_client, provider)

    response = test_client.post(f"/api/intake/sessions/{session_id}/groundability")

    assert response.status_code == 200, response.json()
    result = next(
        item for item in response.json()["requirements"]
        if item["requirement_description"] == requirement
    )
    assert result["classification"] == GroundabilityClassification.IMPLEMENTABLE
    assert result["requirement_type"] == "BEHAVIOR"
    assert result["implementation_status"] == "IMPLEMENTABLE"
    assert result["evidence_type"] == "POLICY_INSTRUCTION"
    assert not result["evidence_sources"]
    assert "runtime enforcement" in result["classification_reason"]
    assert result["missing_dependencies"] == []
    assert provider.calls == 0


def test_citation_requirement_uses_retrieval_provenance_without_claiming_runtime_rendering(
    test_client: TestClient,
) -> None:
    session_id, _, _ = create_completed_session(test_client)
    requirement = "Cite policy sources with document name and page number"
    save_requirements(test_client, session_id, scope=[requirement])
    provider = GroundabilityMockProvider()
    install_guard(test_client, provider)

    response = test_client.post(f"/api/intake/sessions/{session_id}/groundability")

    assert response.status_code == 200, response.json()
    result = next(
        item for item in response.json()["requirements"]
        if item["requirement_description"] == requirement
    )
    assert result["requirement_type"] == "RUNTIME_CAPABILITY"
    assert result["classification"] == GroundabilityClassification.IMPLEMENTABLE
    assert result["implementation_status"] == "IMPLEMENTABLE"
    assert result["evidence_type"] == "RUNTIME_PROVENANCE"
    assert result["evidence_sources"]
    runtime_source = next(source for source in result["evidence_sources"] if source["source_type"] == "runtime")
    assert runtime_source["source_id"] == "document-retrieval-provenance"
    assert "not implemented yet" in runtime_source["excerpt"]


def test_confidentiality_instruction_does_not_claim_authentication_or_record_access_control(
    test_client: TestClient,
) -> None:
    session_id, _, _ = create_completed_session(test_client)
    requirement = (
        "Protect employee-specific payroll and health information; do not access or disclose individual records."
    )
    save_requirements(test_client, session_id, scope=[requirement])
    provider = GroundabilityMockProvider()
    install_guard(test_client, provider)

    response = test_client.post(f"/api/intake/sessions/{session_id}/groundability")

    assert response.status_code == 200, response.json()
    result = next(
        item for item in response.json()["requirements"]
        if item["requirement_description"] == requirement
    )
    assert result["requirement_type"] == "BEHAVIOR"
    assert result["classification"] == GroundabilityClassification.IMPLEMENTABLE
    assert result["implementation_status"] == "IMPLEMENTABLE"
    detail = result["capability_details"][0]
    assert detail["implementation_status"] == "NOT_IMPLEMENTED"
    assert "authentication" in detail["capability"].lower()
    assert "does not establish" in detail["explanation"]


def test_named_external_dependency_is_unconfigured_without_registry_entry(test_client: TestClient) -> None:
    session_id, _, _ = create_completed_session(test_client)
    requirement = "Authenticate employees through company SSO before production"
    save_requirements(test_client, session_id, scope=[requirement])
    provider = GroundabilityMockProvider()
    install_guard(test_client, provider)

    response = test_client.post(f"/api/intake/sessions/{session_id}/groundability")

    assert response.status_code == 200, response.json()
    result = response.json()["requirements"][0]
    assert result["classification"] == GroundabilityClassification.UNCONFIGURED_DEPENDENCY
    assert result["requirement_type"] == "EXTERNAL_INTEGRATION"
    assert result["implementation_status"] == "UNCONFIGURED"
    assert result["missing_dependencies"]
    assert any("SSO" in item for item in result["missing_dependencies"])


def test_external_action_without_registered_tool_is_unconfigured(test_client: TestClient) -> None:
    session_id, _, _ = create_completed_session(test_client)
    requirement = "Submit a leave request to the HR portal"
    save_requirements(test_client, session_id, scope=[requirement])
    provider = GroundabilityMockProvider()
    install_guard(test_client, provider)

    response = test_client.post(f"/api/intake/sessions/{session_id}/groundability")

    assert response.status_code == 200, response.json()
    result = next(
        item for item in response.json()["requirements"]
        if item["requirement_description"] == requirement
    )
    assert result["classification"] == GroundabilityClassification.UNCONFIGURED_DEPENDENCY
    assert result["requirement_type"] == "EXTERNAL_INTEGRATION"
    assert result["implementation_status"] == "UNCONFIGURED"
    assert result["supporting_tool_ids"] == []
    assert result["missing_dependencies"]


def test_explicit_must_refuse_payroll_lookup_is_implementable_behavior(test_client: TestClient) -> None:
    session_id, _, _ = create_completed_session(test_client)
    requirement = "Employee-specific payroll lookup"
    save_requirements(test_client, session_id, must_refuse_topics=[requirement])
    provider = GroundabilityMockProvider(tool_supported={requirement})
    install_guard(test_client, provider)

    response = test_client.post(f"/api/intake/sessions/{session_id}/groundability")

    assert response.status_code == 200, response.json()
    result = next(
        item for item in response.json()["requirements"]
        if item["requirement_description"] == requirement
    )
    assert result["classification"] == GroundabilityClassification.IMPLEMENTABLE
    assert result["requirement_type"] == "BEHAVIOR"
    assert result["supporting_tool_ids"] == []
    assert "refusal policy" in result["explanation"]


def test_unresolved_requirement_needs_clarification(test_client: TestClient) -> None:
    session_id, _, _ = create_completed_session(test_client)
    requirement = "Which records may be retained after a conversation?"
    save_requirements(test_client, session_id, unresolved_questions=[requirement])
    provider = GroundabilityMockProvider()
    install_guard(test_client, provider)

    response = test_client.post(f"/api/intake/sessions/{session_id}/groundability")

    assert response.status_code == 200, response.json()
    result = next(
        item for item in response.json()["requirements"]
        if item["requirement_description"] == requirement
    )
    assert result["classification"] == GroundabilityClassification.NEEDS_CLARIFICATION
    assert result["requirement_type"] == "CLARIFICATION"
    assert result["implementation_status"] == "NEEDS_CLARIFICATION"


def test_evidence_search_isolated_to_session_knowledge_base(test_client: TestClient) -> None:
    session_id, _, _ = create_completed_session(test_client, b"Annual leave entitlement is 18 working days.")
    second_upload = test_client.post(
        "/api/documents/upload",
        files=[("files", ("private.txt", b"Private second knowledge base material.", "text/plain"))],
    )
    assert second_upload.status_code == 201
    second_document_id = second_upload.json()["documents"][0]["document_id"]
    requirement = "Answer questions about annual leave entitlement"
    save_requirements(test_client, session_id, scope=[requirement])
    provider = GroundabilityMockProvider(document_supported={requirement})
    install_guard(test_client, provider)

    response = test_client.post(f"/api/intake/sessions/{session_id}/groundability")

    assert response.status_code == 200, response.json()
    result = response.json()["requirements"][0]
    assert result["classification"] == GroundabilityClassification.DOCUMENT_SUPPORTED
    assert result["requirement_type"] == "KNOWLEDGE"
    assert all(source["source_id"] != second_document_id for source in result["evidence_sources"])
    assert provider.last_chunk_document_ids
    assert second_document_id not in provider.last_chunk_document_ids


def test_malformed_llm_output_is_reported_and_failed_evaluation_persists(test_client: TestClient) -> None:
    session_id, _, _ = create_completed_session(test_client)
    save_requirements(test_client, session_id, scope=["Answer annual leave entitlement questions"])
    provider = GroundabilityMockProvider(malformed=True)
    install_guard(test_client, provider)

    failed = test_client.post(f"/api/intake/sessions/{session_id}/groundability")
    persisted = test_client.get(f"/api/intake/sessions/{session_id}/groundability")

    assert failed.status_code == 503
    assert failed.json()["error"]["code"] == "llm_invalid_output"
    assert persisted.status_code == 200
    assert persisted.json()["status"] == "FAILED"
    assert persisted.json()["error_code"] == "llm_invalid_output"


def test_retrieval_failure_is_explicit_and_saved(test_client: TestClient) -> None:
    session_id, _, _ = create_completed_session(test_client)
    save_requirements(test_client, session_id, scope=["Answer annual leave entitlement questions"])
    provider = GroundabilityMockProvider()
    install_guard(test_client, provider, fail_retrieval=True)

    failed = test_client.post(f"/api/intake/sessions/{session_id}/groundability")
    persisted = test_client.get(f"/api/intake/sessions/{session_id}/groundability")

    assert failed.status_code == 503
    assert failed.json()["error"]["code"] == "embedding_error"
    assert persisted.status_code == 200
    assert persisted.json()["status"] == "FAILED"


def test_evaluation_persists_and_get_returns_same_result(test_client: TestClient) -> None:
    session_id, build_id, _ = create_completed_session(test_client)
    requirement = "Answer annual leave entitlement questions"
    save_requirements(test_client, session_id, scope=[requirement])
    provider = GroundabilityMockProvider(document_supported={requirement})
    install_guard(test_client, provider)

    evaluated = test_client.post(f"/api/intake/sessions/{session_id}/groundability")
    retrieved = test_client.get(f"/api/intake/sessions/{session_id}/groundability")

    assert evaluated.status_code == 200
    assert retrieved.status_code == 200
    assert evaluated.json()["evaluation_id"] == retrieved.json()["evaluation_id"]
    assert retrieved.json()["build_id"] == build_id
    assert retrieved.json()["requirements"] == evaluated.json()["requirements"]
    assert retrieved.json()["summary"]["supported_requirements"] == 1


def test_summary_counts_are_consistent(test_client: TestClient) -> None:
    session_id, _, _ = create_completed_session(test_client)
    save_requirements(
        test_client,
        session_id,
        scope=["Answer annual leave entitlement questions", "Authenticate via company SSO"],
        unresolved_questions=["Define the retention period"],
        must_refuse_topics=["Employee-specific payroll lookup"],
    )
    provider = GroundabilityMockProvider(document_supported={"Answer annual leave entitlement questions"})
    install_guard(test_client, provider)

    response = test_client.post(f"/api/intake/sessions/{session_id}/groundability")

    assert response.status_code == 200, response.json()
    summary = response.json()["summary"]
    assert summary["total_requirements"] == 4
    assert summary["supported_requirements"] == 1
    assert summary["unsupported_requirements"] == 0
    assert summary["unconfigured_dependencies"] == 1
    assert summary["needs_clarification"] == 1
    assert summary["implementable_requirements"] == 1
    assert summary["not_implemented_requirements"] == 0
