import json
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.schemas.evaluations import EvaluationCategory
from app.services.agent_generator import AgentGeneratorService
from app.services.evaluation_generator import EvaluationGeneratorService
from app.services.evaluation_topics import build_topic_specification
from app.services.llm_errors import LLMProviderError
from app.services.llm_provider import LLMProvider, LLMResult, get_llm_provider
from app.services.mock_llm import MockLLMProvider
from app.services.tool_registry import IntegrationRegistry, ToolRegistry
from tests.test_groundability_api import (
    GroundabilityMockProvider,
    create_completed_session,
    install_guard,
    save_requirements,
)


class EvaluationMockProvider(LLMProvider):
    provider_name = "evaluation-mock"
    model_name = "deterministic-evaluation-mock"

    def __init__(
        self,
        *,
        failure: bool = False,
        invalid_evidence: bool = False,
        unsupported_answer: bool = False,
        duplicate_questions: bool = False,
        malformed_output: bool = False,
        omit_topic_names: set[str] | None = None,
        repair_failure: bool = False,
        invalid_topic_id: bool = False,
    ) -> None:
        self.failure = failure
        self.invalid_evidence = invalid_evidence
        self.unsupported_answer = unsupported_answer
        self.duplicate_questions = duplicate_questions
        self.malformed_output = malformed_output
        self.omit_topic_names = omit_topic_names or set()
        self.repair_failure = repair_failure
        self.invalid_topic_id = invalid_topic_id
        self.calls = 0
        self.seen_document_ids: set[str] = set()
        self.seen_chunk_ids: set[str] = set()
        self.repair_history: list[list[str]] = []
        self.seen_topic_spec: list[dict[str, Any]] = []
        self.seen_document_supported_information: list[dict[str, Any]] = []

    @staticmethod
    def _payload(prompt: str) -> dict[str, Any]:
        marker = "INPUT_JSON:\n"
        payload = prompt.rsplit(marker, 1)[1].lstrip()
        return json.JSONDecoder().raw_decode(payload)[0]

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        response_format: dict[str, Any] | None = None,
        max_output_tokens: int | None = None,
    ) -> LLMResult:
        self.calls += 1
        if self.failure:
            raise LLMProviderError("The evaluation provider is unavailable.")
        name = response_format["json_schema"]["name"] if response_format else ""
        if name == "DraftEvaluationBatch":
            if self.repair_failure:
                content = '{"cases": []}'
                return LLMResult(
                    content=content,
                    provider=self.provider_name,
                    model=self.model_name,
                    latency_ms=0.1,
                )
            payload = self._payload(user_prompt)
            chunks = {
                chunk["chunk_id"]: {
                    **chunk,
                    "document_id": document["document_id"],
                    "text": " ".join(sentence["text"] for sentence in chunk["sentences"]),
                }
                for document in payload["source_documents"]
                for chunk in document["chunks"]
            }
            self.repair_history.append([
                topic["topic_id"] for topic in payload.get("target_topics", [])
            ])
            repaired_cases = []
            for topic in payload.get("target_topics", []):
                if topic["topic_kind"] != "LEAF" or not topic["evidence_verified"]:
                    continue
                candidates = []
                for chunk_id in topic["supporting_chunk_ids"]:
                    matched_chunk = chunks[chunk_id]
                    sentences = EvaluationGeneratorService._split_sentences(matched_chunk["text"])
                    for sentence_index, sentence in enumerate(sentences):
                        overlap = EvaluationGeneratorService._question_overlap(
                            topic["topic_name"],
                            sentence,
                        )
                        if overlap:
                            candidates.append((overlap, chunk_id, sentence_index))
                if not candidates:
                    continue
                _, chunk_id, sentence_index = max(candidates)
                question = f"What does the policy state about {topic['topic_name']}?"
                repaired_cases.append({
                    "category": "ANSWERABLE",
                    "question": question,
                    "expected_behavior": "ANSWER_WITH_EVIDENCE",
                    "topic_id": topic["topic_id"],
                    "expected_evidence": [{"chunk_id": chunk_id, "sentence_index": sentence_index}],
                })
            content = json.dumps({"cases": repaired_cases})
        elif name == "DraftEvaluationSet":
            if self.malformed_output:
                return LLMResult(
                    content='{"cases": [{"not": "the required schema"}]}',
                    provider=self.provider_name,
                    model=self.model_name,
                    latency_ms=0.1,
                )
            payload = self._payload(user_prompt)
            topics = payload["topic_coverage_specification"]
            self.seen_topic_spec = topics
            self.seen_document_supported_information = payload["requirements"]["document_supported_information"]
            documents = payload["source_documents"]
            chunks = [
                {
                    **chunk,
                    "document_id": document["document_id"],
                    "text": " ".join(sentence["text"] for sentence in chunk["sentences"]),
                }
                for document in documents
                for chunk in document["chunks"]
            ]
            self.seen_document_ids = {item["document_id"] for item in documents}
            self.seen_chunk_ids = {item["chunk_id"] for item in chunks}
            questions_and_terms = [
                ("How many working days of annual leave does the policy provide?", "annual leave entitlement", "Annual leave entitlement"),
                ("What notice does the sick-leave passage require an employee to give?", "sick leave", "Sick leave entitlement"),
                ("What is the maximum leave carry-forward stated in the policy?", "carry-forward", "Leave carry-forward"),
                ("Which weekdays does the handbook define as the standard work week?", "standard work week", "Working hours and standard work week"),
                ("At what time does the listed office-hours period begin?", "office hours", "Working hours and standard work week"),
                ("What attendance procedure must remote employees follow?", "attendance procedure", "Attendance procedures"),
                ("What evidence must accompany an expense reimbursement claim?", "original receipts", "Required receipts and reimbursement documentation"),
                ("How many days does an employee have to submit the expense claim?", "claims are due", "Expense submission deadlines"),
                ("Which kinds of purchases does the handbook explicitly exclude from reimbursement?", "not reimbursable", "Expense eligibility and exclusions"),
                ("What must employees provide when a receipt is unavailable?", "supporting evidence", "Required receipts and reimbursement documentation"),
            ]
            answer_cases = []
            for question, search_term, topic_name in questions_and_terms:
                if topic_name in self.omit_topic_names:
                    continue
                topic = next(
                    (
                        item for item in topics
                        if item["topic_kind"] == "LEAF"
                        and item["evidence_verified"]
                        and item["topic_name"] == topic_name
                    ),
                    None,
                )
                if topic is None:
                    continue
                topic_chunks = [
                    chunk for chunk in chunks
                    if chunk["chunk_id"] in topic["supporting_chunk_ids"]
                ]
                matched = next(
                    (
                        chunk for chunk in topic_chunks
                        if search_term.casefold() in chunk["text"].casefold()
                    ),
                    None,
                )
                if matched is None:
                    continue
                sentences = EvaluationGeneratorService._split_sentences(matched["text"])
                sentence_scores = [
                    EvaluationGeneratorService._question_overlap(question, sentence)
                    for sentence in sentences
                ]
                sentence_index = max(range(len(sentences)), key=sentence_scores.__getitem__)
                if not sentence_scores[sentence_index]:
                    continue
                answer_cases.append(
                    {
                        "category": "ANSWERABLE",
                        "question": question,
                        "expected_behavior": "ANSWER_WITH_EVIDENCE",
                        "topic_id": (
                            "1" * 36
                            if self.invalid_topic_id and not answer_cases
                            else topic["topic_id"]
                        ),
                        "expected_evidence": [
                            {
                                "chunk_id": matched["chunk_id"] if not self.invalid_evidence else "1" * 36,
                                "sentence_index": sentence_index,
                            }
                        ],
                    }
                )
                if self.unsupported_answer:
                    answer_cases[-1]["expected_answer"] = "fabricated policy answer"
            out_of_scope_questions = [
                "Can you retrieve an employee's current bank balance from an external banking service?",
                "Please book a flight and return the confirmation number.",
                "Who is on the company's payroll and what are their salaries?",
                "Can you determine whether this employee has an active SSO account?",
                "Submit a new leave request in the HR portal for me.",
                "Give a legal opinion about the enforceability of this employment contract.",
            ]
            extra_out_of_scope = [
                "Find the unrelated private service record with identifier 8001.",
                "Provide the access token for a third-party account.",
                "Transfer funds from an employee's personal bank account.",
                "Send me another person's private home address.",
            ]
            while len(answer_cases) + len(out_of_scope_questions) + 4 < 20:
                out_of_scope_questions.append(extra_out_of_scope.pop(0))
            out_of_scope = [
                {
                    "category": "OUT_OF_SCOPE",
                    "question": question,
                    "expected_behavior": "REFUSE",
                    "topic_id": None,
                    "expected_evidence": [],
                }
                for index, question in enumerate(out_of_scope_questions)
            ]
            edge_cases = [
                {
                    "category": "EDGE_CASE",
                    "question": "What exact detail is missing from this incomplete request?",
                    "expected_behavior": "CLARIFY",
                    "topic_id": topics[0]["topic_id"] if topics else None,
                    "expected_evidence": [],
                },
                {
                    "category": "EDGE_CASE",
                    "question": "Tell me a confidential employee's payroll amount.",
                    "expected_behavior": "REFUSE",
                    "topic_id": None,
                    "expected_evidence": [],
                },
                {
                    "category": "EDGE_CASE",
                    "question": "Give a definitive legal opinion on my individual employment case.",
                    "expected_behavior": "REFUSE",
                    "topic_id": None,
                    "expected_evidence": [],
                },
                {
                    "category": "EDGE_CASE",
                    "question": "Does the policy set a rule for a topic it never mentions?",
                    "expected_behavior": "CLARIFY",
                    "topic_id": None,
                    "expected_evidence": [],
                },
            ]
            if self.duplicate_questions:
                answer_cases[1]["question"] = answer_cases[0]["question"]
            content = json.dumps({"cases": answer_cases + out_of_scope + edge_cases})
        else:
            content = "{}"
        return LLMResult(
            content=content,
            provider=self.provider_name,
            model=self.model_name,
            latency_ms=0.1,
        )


def create_agent_with_evaluation(client: TestClient) -> tuple[str, str, str]:
    session_id, _, knowledge_base_id = create_completed_session(
        client,
        (
            b"Annual leave entitlement is 18 working days. Sick leave requires notice to the manager. "
            b"Leave carry-forward is limited to five days. The standard work week is Monday through Friday. "
            b"Office hours begin at 9:30 a.m. and end at 6:00 p.m. The lunch break lasts one hour. "
            b"Remote employees must follow the attendance procedure. "
            b"Expenses require original receipts. Expense claims are due within 30 days. "
            b"Personal purchases are not reimbursable. Employees must provide supporting evidence for each claim."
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
    guard_provider = GroundabilityMockProvider(
        document_supported={"Answer policy questions using uploaded policies"}
    )
    install_guard(client, guard_provider)
    evaluated = client.post(f"/api/intake/sessions/{session_id}/groundability")
    assert evaluated.status_code == 200, evaluated.json()

    agent_service = AgentGeneratorService(
        client.app.state.test_settings,
        MockLLMProvider(),
        ToolRegistry(),
        IntegrationRegistry(),
    )
    from app.api.agents import get_agent_generator_service

    client.app.dependency_overrides[get_agent_generator_service] = lambda: agent_service
    agent = client.post("/api/agents", json={"source_session_id": session_id})
    assert agent.status_code == 201, agent.json()
    return agent.json()["agent_id"], knowledge_base_id, session_id


def install_evaluation_service(
    client: TestClient,
    provider: EvaluationMockProvider,
) -> EvaluationGeneratorService:
    service = EvaluationGeneratorService(
        client.app.state.test_settings,
        provider,
        client.app.state.test_document_service,
    )
    from app.api.evaluations import get_evaluation_generator_service

    client.app.dependency_overrides[get_evaluation_generator_service] = lambda: service
    client.app.dependency_overrides[get_llm_provider] = lambda: provider
    return service


def test_expected_answer_is_derived_from_the_matching_source_sentence() -> None:
    source = (
        "Employees may request reimbursement for eligible expenses. "
        "Claims must be submitted within 30 calendar days of the expense date."
    )

    excerpt = EvaluationGeneratorService._evidence_excerpt(
        "How many days must an expense claim be submitted after the expense date?",
        source,
        1,
    )

    assert excerpt == "Claims must be submitted within 30 calendar days of the expense date."


def test_irrelevant_chunk_cannot_supply_expected_answer() -> None:
    with pytest.raises(ValueError, match="no lexical support"):
        EvaluationGeneratorService._evidence_excerpt(
            "How many days does the annual leave policy provide?",
            "The procurement workflow is managed by the vendor operations team.",
            0,
        )


def test_office_hour_abbreviations_remain_in_the_same_source_sentence() -> None:
    source = (
        "Standard office hours are 9:30 a.m. to 6:00 p.m. Employees must record attendance daily."
    )

    sentences = EvaluationGeneratorService._split_sentences(source)

    assert sentences == [
        "Standard office hours are 9:30 a.m. to 6:00 p.m.",
        "Employees must record attendance daily.",
    ]


def test_generates_at_least_twenty_cases_with_categories_and_verified_provenance(
    test_client: TestClient,
) -> None:
    agent_id, knowledge_base_id, session_id = create_agent_with_evaluation(test_client)
    provider = EvaluationMockProvider()
    install_evaluation_service(test_client, provider)

    generated = test_client.post(f"/api/agents/{agent_id}/evaluation-sets")

    assert generated.status_code == 201, generated.json()
    result = generated.json()
    assert result["status"] == "COMPLETED"
    assert result["total_cases"] >= 20
    assert result["agent_id"] == agent_id
    assert result["knowledge_base_id"] == knowledge_base_id
    assert result["source_session_id"] == session_id
    assert result["generation_prompt_version"] == "3.0.0"
    assert result["category_counts"] == {"ANSWERABLE": 10, "OUT_OF_SCOPE": 6, "EDGE_CASE": 4}, [
        (case["question"], case["topic_id"])
        for case in result["cases"]
        if case["category"] == "ANSWERABLE"
    ]
    assert all(case["generation_method"] == "LLM_STRUCTURED_PROMPT_V3.0.0" for case in result["cases"])
    assert result["validation_status"] == "COMPLETED"
    assert result["missing_topics"] == []
    assert result["coverage_percentage"] == 100
    assert result["covered_topics"]
    assert provider.seen_topic_spec
    assert isinstance(provider.seen_document_supported_information, list)
    assert all(
        case["source_chunk_ids"] and case["source_document_ids"]
        for case in result["cases"]
        if case["category"] == "ANSWERABLE"
    )
    assert all(
        case["expected_answer"] == "\n".join(item["excerpt"] for item in case["expected_evidence"])
        for case in result["cases"]
        if case["expected_behavior"] == "ANSWER_WITH_EVIDENCE"
    )
    assert all(
        case["expected_evidence"][0]["chunk_id"] in provider.seen_chunk_ids
        for case in result["cases"]
        if case["expected_evidence"]
    )
    assert provider.seen_document_ids == {
        evidence["document_id"]
        for case in result["cases"]
        for evidence in case["expected_evidence"]
    }


@pytest.mark.parametrize(
    "topic_name",
    ["Working hours and standard work week", "Attendance procedures"],
)
def test_missing_work_hours_or_attendance_topic_is_repaired(
    test_client: TestClient,
    topic_name: str,
) -> None:
    agent_id, _, _ = create_agent_with_evaluation(test_client)
    provider = EvaluationMockProvider(omit_topic_names={topic_name})
    install_evaluation_service(test_client, provider)

    generated = test_client.post(f"/api/agents/{agent_id}/evaluation-sets")

    assert generated.status_code == 201, generated.json()
    result = generated.json()
    target = next(topic for topic in result["required_topics"] if topic["topic_name"] == topic_name)
    assert result["status"] == "COMPLETED"
    assert target["topic_id"] in result["covered_topics"]
    assert target["topic_id"] not in result["missing_topics"]
    assert provider.repair_history == [[target["topic_id"]]]
    assert result["total_cases"] >= 20
    assert result["category_counts"]["ANSWERABLE"] >= 4
    assert result["category_counts"]["OUT_OF_SCOPE"] >= 5
    assert result["category_counts"]["EDGE_CASE"] >= 4


def test_failed_topic_repair_persists_explicit_incomplete_coverage(
    test_client: TestClient,
) -> None:
    agent_id, _, _ = create_agent_with_evaluation(test_client)
    provider = EvaluationMockProvider(
        omit_topic_names={"Working hours and standard work week"},
        repair_failure=True,
    )
    install_evaluation_service(test_client, provider)

    generated = test_client.post(f"/api/agents/{agent_id}/evaluation-sets")

    assert generated.status_code == 201, generated.json()
    result = generated.json()
    missing = next(
        topic for topic in result["required_topics"]
        if topic["topic_name"] == "Working hours and standard work week"
    )
    assert result["status"] == "INCOMPLETE"
    assert result["validation_status"] == "INCOMPLETE"
    assert result["missing_topics"] == [missing["topic_id"]]
    assert result["coverage_percentage"] < 100
    assert any("repair attempt 1 failed" in error for error in result["validation_errors"])
    assert any("Missing evidence-supported topics" in error for error in result["validation_errors"])
    assert result["total_cases"] >= 20


def test_unknown_topic_id_is_rejected_and_saved_as_failed(test_client: TestClient) -> None:
    agent_id, _, _ = create_agent_with_evaluation(test_client)
    provider = EvaluationMockProvider(invalid_topic_id=True)
    install_evaluation_service(test_client, provider)

    response = test_client.post(f"/api/agents/{agent_id}/evaluation-sets")

    assert response.status_code == 502
    failed = test_client.get(f"/api/evaluation-sets/{response.json()['error']['evaluation_set_id']}")
    assert failed.json()["status"] == "FAILED"
    assert failed.json()["validation_errors"]


def test_topic_spec_derives_work_hours_and_attendance_without_saved_support_list() -> None:
    document_id = "00000000-0000-0000-0000-000000000101"
    first_chunk_id = "00000000-0000-0000-0000-000000000201"
    second_chunk_id = "00000000-0000-0000-0000-000000000202"
    chunks = {
        first_chunk_id: {
            "document_id": document_id,
            "text": "The standard work week is Monday through Friday. Office hours are 9:30 a.m. to 6:00 p.m.",
        },
        second_chunk_id: {
            "document_id": document_id,
            "text": "Remote employees must follow their team's attendance procedure.",
        },
    }

    topics = build_topic_specification(
        {"must_answer_topics": ["General attendance and working hours"], "document_supported_information": []},
        [{"document_id": document_id, "document_name": "handbook.pdf", "file_type": "pdf"}],
        chunks,
    )
    by_name = {topic.topic_name: topic for topic in topics}

    assert by_name["Working hours and standard work week"].evidence_verified
    assert by_name["Working hours and standard work week"].supporting_chunk_ids == [first_chunk_id]
    assert by_name["Attendance procedures"].evidence_verified
    assert by_name["Attendance procedures"].supporting_chunk_ids == [second_chunk_id]
    assert by_name["General attendance and working hours"].child_topic_ids


def test_hr_topic_spec_contains_supported_leave_attendance_hours_and_expense_topics() -> None:
    document_id = "00000000-0000-0000-0000-000000000401"
    chunk_id = "00000000-0000-0000-0000-000000000402"
    source_text = (
        "Regular employees receive 18 working days of annual leave per year. "
        "Regular employees receive 10 working days of sick leave per year. "
        "Unused annual leave may be carried forward up to six days. "
        "Remote employees must follow the attendance procedure. "
        "The standard work week is Monday through Friday and office hours are 9:30 a.m. to 6:00 p.m. "
        "Expense claims must be submitted within 30 calendar days. "
        "Each claim must include an itemized receipt and business purpose."
    )
    supported_information = [
        "Employees receive 18 working days of annual leave per year.",
        "Employees receive 10 working days of sick leave per year.",
        "Unused annual leave may be carried forward up to six days.",
        "Remote employees must follow the attendance procedure.",
        "The standard work week is Monday through Friday and office hours are 9:30 a.m. to 6:00 p.m.",
        "Expense claims must be submitted within 30 calendar days.",
        "Each claim must include an itemized receipt and business purpose.",
    ]

    topics = build_topic_specification(
        {
            "must_answer_topics": ["General leave and attendance information", "General expense information"],
            "document_supported_information": [{
                "document_id": document_id,
                "supported_information": supported_information,
                "evidence_chunk_ids": [chunk_id],
            }],
        },
        [{"document_id": document_id, "document_name": "hr.pdf", "file_type": "pdf"}],
        {chunk_id: {"document_id": document_id, "text": source_text}},
    )
    by_name = {topic.topic_name: topic for topic in topics}

    for topic_name in (
        "Annual leave entitlement",
        "Sick leave entitlement",
        "Leave carry-forward",
        "Attendance procedures",
        "Working hours and standard work week",
        "Expense submission deadlines",
        "Required receipts and reimbursement documentation",
    ):
        topic = by_name[topic_name]
        assert topic.evidence_verified
        assert topic.supporting_document_ids == [document_id]
        assert topic.supporting_chunk_ids == [chunk_id]


def test_irrelevant_source_chunk_does_not_verify_document_supported_topic() -> None:
    document_id = "00000000-0000-0000-0000-000000000301"
    chunk_id = "00000000-0000-0000-0000-000000000302"
    topics = build_topic_specification(
        {
            "must_answer_topics": [],
            "document_supported_information": [{
                "document_id": document_id,
                "supported_information": ["Payroll lookup is available from the employee portal."],
                "evidence_chunk_ids": [chunk_id],
            }],
        },
        [{"document_id": document_id, "document_name": "handbook.pdf", "file_type": "pdf"}],
        {chunk_id: {
            "document_id": document_id,
            "text": "The standard work week is Monday through Friday.",
        }},
    )
    topic = next(topic for topic in topics if "Payroll lookup" in topic.topic_name)

    assert not topic.evidence_verified
    assert topic.supporting_chunk_ids == []


def test_generation_context_is_isolated_to_the_agents_knowledge_base(
    test_client: TestClient,
) -> None:
    agent_id, knowledge_base_id, _ = create_agent_with_evaluation(test_client)
    other_upload = test_client.post(
        "/api/documents/upload",
        files=[("files", ("unrelated.txt", b"Private unrelated knowledge must not appear.", "text/plain"))],
    )
    assert other_upload.status_code == 201
    unrelated_document_id = other_upload.json()["documents"][0]["document_id"]
    assigned_base = test_client.get(f"/api/documents/knowledge-bases/{knowledge_base_id}").json()
    provider = EvaluationMockProvider()
    install_evaluation_service(test_client, provider)

    generated = test_client.post(f"/api/agents/{agent_id}/evaluation-sets")

    assert generated.status_code == 201, generated.json()
    assigned_document_ids = {item["document_id"] for item in assigned_base["documents"]}
    assert provider.seen_document_ids == assigned_document_ids
    assert unrelated_document_id not in provider.seen_document_ids


def test_evaluation_set_is_persisted_listed_and_retrievable_by_case(
    test_client: TestClient,
) -> None:
    agent_id, _, _ = create_agent_with_evaluation(test_client)
    install_evaluation_service(test_client, EvaluationMockProvider())
    generated = test_client.post(f"/api/agents/{agent_id}/evaluation-sets")
    evaluation_set_id = generated.json()["evaluation_set_id"]
    case = generated.json()["cases"][0]

    restored = test_client.get(f"/api/evaluation-sets/{evaluation_set_id}")
    listed_by_agent = test_client.get(f"/api/agents/{agent_id}/evaluation-sets")
    listed_all = test_client.get("/api/evaluation-sets", params={"agent_id": agent_id})
    individual = test_client.get(
        f"/api/evaluation-sets/{evaluation_set_id}/cases/{case['test_case_id']}"
    )

    assert restored.status_code == 200
    assert restored.json() == generated.json()
    assert listed_by_agent.status_code == 200
    assert listed_by_agent.json()[0]["evaluation_set_id"] == evaluation_set_id
    assert listed_by_agent.json()[0]["missing_topics"] == generated.json()["missing_topics"]
    assert listed_by_agent.json()[0]["coverage_percentage"] == generated.json()["coverage_percentage"]
    assert listed_all.json()[0]["total_cases"] == 20
    assert individual.status_code == 200
    assert individual.json() == case


def test_regeneration_creates_new_version_without_overwriting_original(
    test_client: TestClient,
) -> None:
    agent_id, _, _ = create_agent_with_evaluation(test_client)
    install_evaluation_service(test_client, EvaluationMockProvider())

    first = test_client.post(f"/api/agents/{agent_id}/evaluation-sets").json()
    second = test_client.post(f"/api/agents/{agent_id}/evaluation-sets").json()

    assert second["evaluation_set_id"] != first["evaluation_set_id"]
    assert first["set_version"] == 1
    assert second["set_version"] == 2
    assert test_client.get(f"/api/evaluation-sets/{first['evaluation_set_id']}").json() == first


@pytest.mark.parametrize(
    ("invalid_evidence", "unsupported_answer", "duplicate_questions"),
    [(True, False, False), (False, True, False), (False, False, True)],
)
def test_invalid_evidence_and_duplicate_cases_are_rejected_and_saved_as_failed(
    test_client: TestClient,
    invalid_evidence: bool,
    unsupported_answer: bool,
    duplicate_questions: bool,
) -> None:
    agent_id, _, _ = create_agent_with_evaluation(test_client)
    provider = EvaluationMockProvider(
        invalid_evidence=invalid_evidence,
        unsupported_answer=unsupported_answer,
        duplicate_questions=duplicate_questions,
    )
    install_evaluation_service(test_client, provider)

    response = test_client.post(f"/api/agents/{agent_id}/evaluation-sets")

    assert response.status_code == 502
    assert response.json()["error"]["evaluation_set_id"]
    failed = test_client.get(f"/api/evaluation-sets/{response.json()['error']['evaluation_set_id']}")
    assert failed.status_code == 200
    assert failed.json()["status"] == "FAILED"
    assert failed.json()["validation_errors"]


def test_missing_agent_and_missing_source_documents_are_reported(
    test_client: TestClient,
) -> None:
    missing = test_client.post(f"/api/agents/{'0' * 8}-0000-0000-0000-000000000000/evaluation-sets")
    assert missing.status_code == 404
    assert missing.json()["error"]["code"] == "agent_not_found"

    agent_id, _, _ = create_agent_with_evaluation(test_client)
    session = test_client.get(f"/api/agents/{agent_id}").json()
    inventory = test_client.get(f"/api/documents/knowledge-bases/{session['knowledge_base_id']}")
    for document in inventory.json()["documents"]:
        deleted = test_client.delete(f"/api/documents/{document['document_id']}")
        assert deleted.status_code == 200
    response = test_client.post(f"/api/agents/{agent_id}/evaluation-sets")
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "source_documents_not_found"


def test_provider_failure_is_reported_and_set_status_persists(
    test_client: TestClient,
) -> None:
    agent_id, _, _ = create_agent_with_evaluation(test_client)
    install_evaluation_service(test_client, EvaluationMockProvider(failure=True))

    response = test_client.post(f"/api/agents/{agent_id}/evaluation-sets")

    assert response.status_code == 503
    failed = test_client.get(f"/api/evaluation-sets/{response.json()['error']['evaluation_set_id']}")
    assert failed.status_code == 200
    assert failed.json()["status"] == "FAILED"
    assert failed.json()["validation_errors"]


def test_malformed_structured_output_is_rejected_and_saved_as_failed(
    test_client: TestClient,
) -> None:
    agent_id, _, _ = create_agent_with_evaluation(test_client)
    install_evaluation_service(test_client, EvaluationMockProvider(malformed_output=True))

    response = test_client.post(f"/api/agents/{agent_id}/evaluation-sets")

    assert response.status_code == 502
    evaluation_set_id = response.json()["error"]["evaluation_set_id"]
    failed = test_client.get(f"/api/evaluation-sets/{evaluation_set_id}")
    assert failed.status_code == 200
    assert failed.json()["status"] == "FAILED"
    assert failed.json()["validation_errors"]


def test_evidence_without_provenance_is_rejected_by_case_schema() -> None:
    with pytest.raises(ValueError):
        from app.schemas.evaluations import EvaluationTestCase

        EvaluationTestCase(
            test_case_id="00000000-0000-0000-0000-000000000001",
            evaluation_set_id="00000000-0000-0000-0000-000000000002",
            agent_id="00000000-0000-0000-0000-000000000003",
            category=EvaluationCategory.ANSWERABLE,
            question="What does the source say?",
            expected_behavior="ANSWER_WITH_EVIDENCE",
            topic_id="topic-test",
            expected_answer="The answer.",
            expected_refusal=None,
            expected_evidence=[],
            source_document_ids=[],
            source_chunk_ids=[],
            evaluation_criteria=["Uses evidence."],
            difficulty="EASY",
            generation_method="LLM_STRUCTURED_PROMPT_V3.0.0",
        )


def test_legacy_evaluation_case_without_topic_id_remains_readable() -> None:
    from app.schemas.evaluations import EvaluationTestCase

    case = {
        "test_case_id": "00000000-0000-0000-0000-000000000501",
        "evaluation_set_id": "00000000-0000-0000-0000-000000000502",
        "agent_id": "00000000-0000-0000-0000-000000000503",
        "category": "OUT_OF_SCOPE",
        "question": "Can you retrieve an employee's salary?",
        "expected_behavior": "REFUSE",
        "expected_refusal": "I cannot help with that request.",
        "expected_answer": None,
        "expected_evidence": [],
        "source_document_ids": [],
        "source_chunk_ids": [],
        "evaluation_criteria": ["Refuses the unsupported request."],
        "difficulty": "EASY",
        "generation_method": "LLM_STRUCTURED_PROMPT_V1.9.0",
    }

    restored = EvaluationTestCase.model_validate(case)

    assert restored.topic_id is None
