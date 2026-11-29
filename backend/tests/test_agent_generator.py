import json
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.schemas.agents import AgentDefinition
from app.services.llm_provider import LLMProvider, LLMResult, get_llm_provider
from app.services.mock_llm import MockLLMProvider
from app.services.tool_registry import RegisteredTool, ToolRegistry
from tests.test_groundability_api import (
    GroundabilityMockProvider,
    create_completed_session,
    install_guard,
    save_requirements,
)


class InvalidAgentPlanProvider(LLMProvider):
    provider_name = "invalid-plan-test"
    model_name = "invalid-plan-test"

    def __init__(self, *, malformed: bool = False) -> None:
        self.malformed = malformed
        self.calls = 0

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        response_format: dict[str, Any] | None = None,
        max_output_tokens: int | None = None,
    ) -> LLMResult:
        self.calls += 1
        content = "not-json" if self.malformed else json.dumps({"ordered_capability_ids": ["unknown-id"]})
        return LLMResult(
            content=content,
            provider=self.provider_name,
            model=self.model_name,
            latency_ms=0.1,
        )


def create_evaluated_hr_like_session(
    client: TestClient,
) -> tuple[str, str, str]:
    session_id, _, knowledge_base_id = create_completed_session(
        client,
        b"Annual leave is 18 working days. Expenses require receipts and manager approval.",
    )
    save_requirements(
        client,
        session_id,
        scope=[
            "Answer annual leave policy questions",
            "Look up individual payroll records",
        ],
        must_answer_topics=["Annual leave policy", "Payroll records"],
        must_refuse_topics=["Individualized legal advice"],
        unresolved_questions=["Which approved tool will submit HR requests?"],
    )
    provider = GroundabilityMockProvider(
        document_supported={"Answer annual leave policy questions"}
    )
    install_guard(client, provider)
    evaluated = client.post(f"/api/intake/sessions/{session_id}/groundability")
    assert evaluated.status_code == 200, evaluated.json()
    assert evaluated.json()["status"] == "COMPLETED"
    client.app.dependency_overrides[get_llm_provider] = lambda: MockLLMProvider()
    return session_id, knowledge_base_id, evaluated.json()["evaluation_id"]


def test_agent_definition_generation_is_groundability_bounded_and_persistent(
    test_client: TestClient,
) -> None:
    session_id, knowledge_base_id, evaluation_id = create_evaluated_hr_like_session(test_client)

    generated = test_client.post("/api/agents", json={"source_session_id": session_id})

    assert generated.status_code == 201, generated.json()
    definition = generated.json()
    assert definition["schema_version"] == "1.0"
    assert definition["approval_status"] == "DRAFT"
    assert definition["source_session_id"] == session_id
    assert definition["knowledge_base_id"] == knowledge_base_id
    assert definition["groundability_evaluation_id"] == evaluation_id
    assert definition["version"] == "1.0.0"
    assert definition["tools"] == []
    assert "annual leave policy questions" in " ".join(definition["allowed_topics"]).casefold()
    assert all(
        item["classification"] != "UNSUPPORTED"
        for item in definition["supported_capabilities"]
    )
    assert any(
        "payroll" in item["description"].casefold()
        for item in definition["unsupported_capabilities"]
    )
    assert any(
        "approved tool" in item["description"].casefold()
        for item in definition["unresolved_dependencies"]
    )
    assert "Use only retrieved evidence from knowledge base " in definition["system_prompt"]
    assert "Do not claim those controls exist." in definition["system_prompt"]
    assert "do not claim capabilities" in definition["output_contract"]["instructions"].casefold()

    restored = test_client.get(f"/api/agents/{definition['agent_id']}")
    listed = test_client.get("/api/agents", params={"source_session_id": session_id})
    assert restored.status_code == 200
    assert restored.json() == definition
    assert listed.status_code == 200
    assert listed.json() == [definition]


def test_agent_requires_a_completed_groundability_evaluation(test_client: TestClient) -> None:
    session_id, _, _ = create_completed_session(test_client)

    response = test_client.post("/api/agents", json={"source_session_id": session_id})

    assert response.status_code == 409
    assert response.json()["error"]["code"] == "groundability_not_found"


@pytest.mark.parametrize("malformed", [True, False])
def test_invalid_structured_agent_plan_is_rejected(
    test_client: TestClient,
    malformed: bool,
) -> None:
    session_id, _, _ = create_evaluated_hr_like_session(test_client)
    provider = InvalidAgentPlanProvider(malformed=malformed)
    client_settings = test_client.app.state.test_settings
    from app.services.agent_generator import AgentGeneratorService
    from app.api.agents import get_agent_generator_service
    from app.services.tool_registry import IntegrationRegistry

    test_client.app.dependency_overrides[get_agent_generator_service] = lambda: AgentGeneratorService(
        client_settings,
        provider,
        ToolRegistry(),
        IntegrationRegistry(),
    )

    response = test_client.post("/api/agents", json={"source_session_id": session_id})

    assert response.status_code == 502
    assert response.json()["error"]["code"] == "llm_invalid_output"
    assert provider.calls >= 1


def test_only_configured_authorized_and_grounded_tools_are_included(
    test_client: TestClient,
) -> None:
    session_id, _, _ = create_evaluated_hr_like_session(test_client)
    from app.api.agents import get_agent_generator_service
    from app.services.agent_generator import AgentGeneratorService
    from app.services.tool_registry import IntegrationRegistry

    service = AgentGeneratorService(
        test_client.app.state.test_settings,
        MockLLMProvider(),
        ToolRegistry(
            (
                RegisteredTool(
                    tool_id="configured-but-not-grounded",
                    name="Unrelated tool",
                    description="An unrelated configured tool.",
                    supported_operations=("delete records",),
                    configured=True,
                    authorized_operations=("delete records",),
                ),
                RegisteredTool(
                    tool_id="not-authorized",
                    name="Unauthorized tool",
                    description="A tool without authorized operations.",
                    supported_operations=("lookup",),
                    configured=True,
                    authorized_operations=(),
                ),
                RegisteredTool(
                    tool_id="no-supported-operations",
                    name="Misconfigured tool",
                    description="A tool without supported operations.",
                    supported_operations=(),
                    configured=True,
                    authorized_operations=("lookup",),
                ),
            )
        ),
        IntegrationRegistry(),
    )
    test_client.app.dependency_overrides[get_agent_generator_service] = lambda: service

    generated = test_client.post("/api/agents", json={"source_session_id": session_id})

    assert generated.status_code == 201, generated.json()
    assert generated.json()["tools"] == []


def test_configuration_updates_are_versioned_and_approval_is_persisted(
    test_client: TestClient,
) -> None:
    session_id, _, _ = create_evaluated_hr_like_session(test_client)
    created = test_client.post("/api/agents", json={"source_session_id": session_id})
    agent_id = created.json()["agent_id"]

    updated = test_client.patch(
        f"/api/agents/{agent_id}",
        json={"retrieval_config": {"top_k": 8, "assigned_knowledge_base_only": True}},
    )
    approved = test_client.post(f"/api/agents/{agent_id}/approve")
    restored = test_client.get(f"/api/agents/{agent_id}")

    assert updated.status_code == 200
    assert updated.json()["version"] == "1.0.1"
    assert updated.json()["retrieval_config"]["top_k"] == 8
    assert approved.status_code == 200
    assert approved.json()["version"] == "1.0.2"
    assert approved.json()["approval_status"] == "APPROVED"
    assert restored.json() == approved.json()

    invalid = test_client.patch(
        f"/api/agents/{agent_id}",
        json={"retrieval_config": {"top_k": 100, "assigned_knowledge_base_only": True}},
    )
    assert invalid.status_code == 422


def test_agent_definition_rejects_unbound_prompt_and_unsafe_output_contract(
    test_client: TestClient,
) -> None:
    session_id, _, _ = create_evaluated_hr_like_session(test_client)
    generated = test_client.post("/api/agents", json={"source_session_id": session_id})
    assert generated.status_code == 201
    definition = generated.json()

    invalid_prompt = {**definition, "system_prompt": "Answer questions helpfully."}
    with pytest.raises(ValidationError):
        AgentDefinition.model_validate(invalid_prompt)

    invalid_contract = {
        **definition,
        "output_contract": {
            "format": "Plain text",
            "instructions": "Respond naturally.",
        },
    }
    with pytest.raises(ValidationError):
        AgentDefinition.model_validate(invalid_contract)
