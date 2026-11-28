from fastapi.testclient import TestClient
from pydantic import ValidationError
import pytest

from app.schemas.intake import (
    DocumentInventory,
    DocumentPassage,
    InventoryDocument,
    InventoryFinding,
    RequirementsDocument,
)
from app.services.intake_service import IntakeService
from app.services.llm_provider import get_llm_provider
from tests.fakes import InterviewQuestionMockProvider


def create_knowledge_base(client: TestClient) -> tuple[str, str]:
    response = client.post(
        "/api/documents/upload",
        files=[("files", ("guide.txt", b"Approved policy: support agents must cite the source document.", "text/plain"))],
    )
    assert response.status_code == 201
    return response.json()["knowledge_base_id"], response.json()["documents"][0]["document_id"]


def test_intake_prompt_context_keeps_evidence_ids_but_omits_raw_passages() -> None:
    chunk_id = "00000000-0000-0000-0000-000000000003"
    inventory = DocumentInventory(
        knowledge_base_id="00000000-0000-0000-0000-000000000001",
        documents=[
            InventoryDocument(
                document_id="00000000-0000-0000-0000-000000000002",
                document_name="policy.pdf",
                file_type="pdf",
                topics=["leave"],
                document_contains=[
                    InventoryFinding(statement="Leave policies are documented.", evidence_chunk_ids=[chunk_id])
                ],
                inferred_topics=[],
                representative_chunk_ids=[chunk_id],
                representative_passages=[DocumentPassage(chunk_id=chunk_id, text="Raw source passage.")],
            )
        ],
    )

    context = IntakeService._inventory_prompt_context(inventory)

    assert "representative_passages" not in context["documents"][0]
    assert context["documents"][0]["representative_chunk_ids"] == [chunk_id]
    assert context["documents"][0]["document_contains"][0]["evidence_chunk_ids"] == [chunk_id]


def test_llm_info_and_diagnostic_identify_explicit_mock_mode(test_client: TestClient) -> None:
    info = test_client.get("/api/llm/info")
    diagnostic = test_client.post("/api/llm/diagnostics")

    assert info.status_code == 200
    assert info.json()["provider"] == "mock"
    assert info.json()["inference_mode"] == "mock"
    assert info.json()["configured"] is True
    assert diagnostic.status_code == 200
    assert diagnostic.json()["connected"] is True
    assert diagnostic.json()["structured_output_supported"] is True


def test_intake_inspects_sources_persists_session_and_saves_requirements(test_client: TestClient) -> None:
    knowledge_base_id, document_id = create_knowledge_base(test_client)
    knowledge_bases = test_client.get("/api/documents/knowledge-bases")
    assert knowledge_bases.status_code == 200
    assert knowledge_bases.json()[0]["knowledge_base_id"] == knowledge_base_id

    started = test_client.post(
        "/api/intake/sessions",
        json={
            "brief": "Build an internal assistant that answers policy questions.",
            "knowledge_base_id": knowledge_base_id,
        },
    )
    assert started.status_code == 201, started.json()
    session = started.json()
    assert session["status"] == "READY_TO_FINALIZE"
    assert session["questions_asked"] == 0
    assert session["document_inventory"]["documents"][0]["document_id"] == document_id
    assert session["document_inventory"]["documents"][0]["representative_passages"]

    restored = test_client.get(f"/api/intake/sessions/{session['session_id']}")
    assert restored.status_code == 200
    assert restored.json()["original_brief"] == session["original_brief"]
    assert restored.json()["session_id"] == session["session_id"]

    finalized = test_client.post(f"/api/intake/sessions/{session['session_id']}/finalize", json={})
    assert finalized.status_code == 200
    result = finalized.json()
    assert result["status"] == "COMPLETED"
    assert result["requirements"]["document_sources"][0]["document_id"] == document_id
    assert "artifact_path" not in result
    assert (test_client.app.state.test_settings.requirements_storage_dir / f"{result['build_id']}.json").exists()

    requirements = test_client.get(f"/api/intake/sessions/{session['session_id']}/requirements")
    assert requirements.status_code == 200
    assert requirements.json()["requirements"]["agent_name"] == result["requirements"]["agent_name"]


def test_intake_sessions_are_isolated(test_client: TestClient) -> None:
    knowledge_base_id, _ = create_knowledge_base(test_client)
    sessions = []
    for brief in ("Build a policy assistant for employees.", "Build a training assistant for managers."):
        response = test_client.post(
            "/api/intake/sessions",
            json={"brief": brief, "knowledge_base_id": knowledge_base_id},
        )
        assert response.status_code == 201
        sessions.append(response.json())

    assert sessions[0]["session_id"] != sessions[1]["session_id"]
    assert sessions[0]["build_id"] != sessions[1]["build_id"]
    assert sessions[0]["original_brief"] != sessions[1]["original_brief"]
    fetched = test_client.get(f"/api/intake/sessions/{sessions[0]['session_id']}")
    assert fetched.json()["original_brief"] == sessions[0]["original_brief"]


def test_invalid_knowledge_base_is_rejected(test_client: TestClient) -> None:
    response = test_client.post(
        "/api/intake/sessions",
        json={"brief": "Build an assistant with a defined purpose.", "knowledge_base_id": "not-a-uuid"},
    )

    assert response.status_code == 404
    assert response.json()["error"]["code"] == "invalid_knowledge_base"


def test_interview_enforces_five_question_limit(test_client: TestClient) -> None:
    test_client.app.dependency_overrides[get_llm_provider] = lambda: InterviewQuestionMockProvider()
    knowledge_base_id, _ = create_knowledge_base(test_client)
    started = test_client.post(
        "/api/intake/sessions",
        json={"brief": "Build a useful assistant for internal users.", "knowledge_base_id": knowledge_base_id},
    )
    assert started.status_code == 201
    current = started.json()
    assert current["questions_asked"] == 1
    assert current["current_question"]["question"] == "Clarification 1?"

    for count in range(1, 6):
        response = test_client.post(
            f"/api/intake/sessions/{current['session_id']}/answer",
            json={"answer": f"Answer {count}"},
        )
        assert response.status_code == 200
        current = response.json()
        assert current["questions_asked"] <= 5

    assert current["questions_asked"] == 5
    assert current["status"] == "READY_TO_FINALIZE"
    assert current["current_question"] is None


def test_interviewer_can_finish_without_clarifying_questions(test_client: TestClient) -> None:
    test_client.app.dependency_overrides[get_llm_provider] = lambda: InterviewQuestionMockProvider(complete_after=0)
    knowledge_base_id, _ = create_knowledge_base(test_client)

    started = test_client.post(
        "/api/intake/sessions",
        json={"brief": "Build an assistant with a complete scope.", "knowledge_base_id": knowledge_base_id},
    )

    assert started.status_code == 201
    assert started.json()["status"] == "READY_TO_FINALIZE"
    assert started.json()["questions_asked"] == 0
    assert started.json()["current_question"] is None


def test_skipped_interview_question_is_recorded(test_client: TestClient) -> None:
    test_client.app.dependency_overrides[get_llm_provider] = lambda: InterviewQuestionMockProvider()
    knowledge_base_id, _ = create_knowledge_base(test_client)
    started = test_client.post(
        "/api/intake/sessions",
        json={"brief": "Build an assistant for a workflow.", "knowledge_base_id": knowledge_base_id},
    ).json()

    skipped = test_client.post(
        f"/api/intake/sessions/{started['session_id']}/answer",
        json={"skip": True},
    )

    assert skipped.status_code == 200
    skipped_answer = next(message for message in skipped.json()["conversation"] if message["role"] == "user")
    assert skipped_answer["skipped"] is True
    assert skipped_answer["content"] == "[Question skipped]"
    assert skipped.json()["questions_asked"] == 2


def test_editing_requirements_persists_only_validated_changes(test_client: TestClient) -> None:
    knowledge_base_id, _ = create_knowledge_base(test_client)
    started = test_client.post(
        "/api/intake/sessions",
        json={"brief": "Build a policy assistant for employees.", "knowledge_base_id": knowledge_base_id},
    ).json()
    completed = test_client.post(f"/api/intake/sessions/{started['session_id']}/finalize", json={}).json()
    requirements = completed["requirements"]
    requirements["agent_name"] = "Updated Policy Assistant"

    saved = test_client.post(
        f"/api/intake/sessions/{started['session_id']}/finalize",
        json={"requirements_override": requirements},
    )

    assert saved.status_code == 200
    assert saved.json()["requirements"]["agent_name"] == "Updated Policy Assistant"

    requirements["document_sources"] = [{"document_id": "00000000-0000-0000-0000-000000000001", "document_name": "invented.txt", "file_type": "txt"}]
    invalid = test_client.post(
        f"/api/intake/sessions/{started['session_id']}/finalize",
        json={"requirements_override": requirements},
    )
    assert invalid.status_code == 422
    assert invalid.json()["error"]["code"] == "invalid_requirements"


def test_intake_uploads_do_not_return_internal_paths(test_client: TestClient) -> None:
    knowledge_base_id, _ = create_knowledge_base(test_client)
    started = test_client.post(
        "/api/intake/sessions",
        json={"brief": "Build a policy assistant for employees.", "knowledge_base_id": knowledge_base_id},
    ).json()
    finalized = test_client.post(f"/api/intake/sessions/{started['session_id']}/finalize", json={})

    assert finalized.status_code == 200
    assert "artifact_path" not in finalized.json()
    assert "storage" not in finalized.text


def test_requirements_schema_rejects_missing_and_unexpected_fields() -> None:
    with pytest.raises(ValidationError):
        RequirementsDocument.model_validate({"agent_name": "Incomplete"})

    with pytest.raises(ValidationError):
        RequirementsDocument.model_validate({"agent_name": "Agent", "executable_python": "print('no')"})
