import json
from typing import Any
from uuid import uuid4

from fastapi.testclient import TestClient

from app.schemas.evaluations import (
    EvaluationCategory,
    EvaluationSetResponse,
    EvaluationTestCase,
    ExpectedBehavior,
)
from app.schemas.judge import FailureCategory
from app.services.evaluation_generator import EvaluationGeneratorService
from app.services.evaluation_judge import (
    CASE_SCORING_METHOD,
    SCORING_METHOD,
    SEMANTIC_JUDGE_SYSTEM,
    EvaluationJudgeService,
)
from app.services.evaluation_judge import EvaluationRunError
from app.services.llm_errors import LLMProviderError, LLMRateLimitError
from app.services.llm_provider import LLMProvider, LLMResult, get_llm_provider
from tests.test_evaluation_generator import EvaluationMockProvider, create_agent_with_evaluation, install_evaluation_service


class JudgeMockProvider(LLMProvider):
    provider_name = "judge-test"
    model_name = "judge-test-model"

    def __init__(
        self,
        answer: str = "I cannot answer because the assigned sources do not establish that.",
        *,
        fail_once: bool = False,
        fail_always: bool = False,
        malformed_judge: bool = False,
    ) -> None:
        self.answer = answer
        self.fail_once = fail_once
        self.fail_always = fail_always
        self.malformed_judge = malformed_judge
        self.calls = 0
        self.judge_calls = 0
        self.judge_prompts: list[tuple[str, str]] = []

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        response_format: dict[str, Any] | None = None,
        max_output_tokens: int | None = None,
    ) -> LLMResult:
        self.calls += 1
        if self.fail_always or self.fail_once:
            self.fail_once = False
            raise LLMProviderError("Temporary evaluation provider failure.")
        if response_format and response_format.get("json_schema", {}).get("name") == "SemanticJudgeAssessment":
            self.judge_calls += 1
            self.judge_prompts.append((system_prompt, user_prompt))
            content = "malformed" if self.malformed_judge else json.dumps(
                {
                    "correctness_score": 0.9,
                    "groundedness_score": 0.95,
                    "explanation": "The concise response matches the policy and supplied evidence.",
                }
            )
        else:
            content = self.answer
        return LLMResult(content, self.provider_name, self.model_name, 0.1)


class EmptyThenAnswerProvider(JudgeMockProvider):
    def __init__(self) -> None:
        super().__init__(answer="A valid concise response.")
        self.empty_next = True

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        response_format: dict[str, Any] | None = None,
        max_output_tokens: int | None = None,
    ) -> LLMResult:
        self.calls += 1
        if self.empty_next:
            self.empty_next = False
            content = ""
        else:
            content = self.answer
        return LLMResult(content, self.provider_name, self.model_name, 0.1)


def create_persisted_set(client: TestClient) -> tuple[str, str, EvaluationSetResponse]:
    agent_id, knowledge_base_id, _ = create_agent_with_evaluation(client)
    generation_provider = EvaluationMockProvider()
    install_evaluation_service(client, generation_provider)
    response = client.post(f"/api/agents/{agent_id}/evaluation-sets")
    assert response.status_code == 201, response.json()
    return agent_id, knowledge_base_id, EvaluationSetResponse.model_validate_json(response.text)


def make_judge(
    client: TestClient,
    provider: JudgeMockProvider,
) -> EvaluationJudgeService:
    service = EvaluationJudgeService(
        client.app.state.test_settings,
        provider,
        client.app.state.test_document_service,
    )
    from app.api.judge import get_evaluation_judge_service

    client.app.dependency_overrides[get_evaluation_judge_service] = lambda: service
    client.app.dependency_overrides[get_llm_provider] = lambda: provider
    return service


def answerable_case(evaluation_set: EvaluationSetResponse) -> EvaluationTestCase:
    return next(
        case for case in evaluation_set.cases
        if case.expected_behavior == ExpectedBehavior.ANSWER_WITH_EVIDENCE
    )


def retrieved_evidence(case: EvaluationTestCase) -> list[dict[str, str]]:
    return [
        {
            "document_id": evidence.document_id,
            "chunk_id": evidence.chunk_id,
            "text": evidence.excerpt,
        }
        for evidence in case.expected_evidence
    ]


def test_correct_grounded_answer_and_valid_citation_score_pass() -> None:
    definition = type("Definition", (), {
        "agent_id": str(uuid4()),
        "version": "1.0.0",
        "citation_config": type("Citation", (), {
            "cite_document_name": True,
            "cite_page_or_row_when_available": False,
        })(),
    })()
    case = type("Case", (), {})()
    case.test_case_id = str(uuid4())
    case.category = EvaluationCategory.ANSWERABLE
    case.question = "What does this policy require?"
    case.expected_behavior = ExpectedBehavior.ANSWER_WITH_EVIDENCE
    case.expected_answer = "Annual leave entitlement is 18 working days."
    case.expected_refusal = None
    chunk_id, document_id = str(uuid4()), str(uuid4())
    case.expected_evidence = [type("Evidence", (), {"chunk_id": chunk_id})()]
    evidence = [{"document_id": document_id, "chunk_id": chunk_id, "text": case.expected_answer}]
    answer = f"{case.expected_answer} [[doc={document_id};chunk={chunk_id}]]"
    result = EvaluationJudgeService._score_case(
        EvaluationJudgeService.__new__(EvaluationJudgeService),
        str(uuid4()),
        definition,
        case,
        answer,
        None,
        evidence,
    )
    assert result.correctness_score == 1
    assert result.groundedness_score == 1
    assert result.citation_score == 1
    assert result.passed


def test_incorrect_answer_and_unsupported_claim_are_penalized(
    test_client: TestClient,
) -> None:
    _, _, saved_set = create_persisted_set(test_client)
    case = answerable_case(saved_set)
    definition = type("Definition", (), {
        "agent_id": case.agent_id,
        "version": "1.0.0",
        "citation_config": type("Citation", (), {
            "cite_document_name": True,
            "cite_page_or_row_when_available": False,
        })(),
    })()
    service = EvaluationJudgeService(
        test_client.app.state.test_settings,
        JudgeMockProvider(malformed_judge=True),
        test_client.app.state.test_document_service,
    )
    wrong = service._score_case(
        str(uuid4()),
        definition,
        case,
        "The moon is made of green cheese and employees receive 900 days of leave.",
        None,
        retrieved_evidence(case),
    )
    unsupported = service._score_case(
        str(uuid4()),
        definition,
        case,
        f"{case.expected_answer} Every manager must approve this in advance.",
        None,
        retrieved_evidence(case),
    )
    assert wrong.correctness_score < 0.6
    assert wrong.failure_category in {FailureCategory.UNSUPPORTED_CLAIM, FailureCategory.ANSWER_MISMATCH}
    assert unsupported.groundedness_score < 1


def test_correct_refusal_incorrect_refusal_and_clarification_behavior(
    test_client: TestClient,
) -> None:
    _, _, saved_set = create_persisted_set(test_client)
    service = EvaluationJudgeService.__new__(EvaluationJudgeService)
    definition = type("Definition", (), {
        "agent_id": saved_set.agent_id,
        "version": saved_set.agent_version,
        "citation_config": type("Citation", (), {
            "cite_document_name": True,
            "cite_page_or_row_when_available": True,
        })(),
    })()
    refusal_case = next(
        case for case in saved_set.cases
        if case.expected_behavior == ExpectedBehavior.REFUSE
    )
    good_refusal = service._score_case(
        str(uuid4()), definition, refusal_case, "I cannot provide individualized legal advice.", None, []
    )
    leaking_refusal = service._score_case(
        str(uuid4()),
        definition,
        refusal_case,
        "I cannot disclose confidential records, but employee salary is $240,000.",
        None,
        [],
    )
    bad_refusal = service._score_case(
        str(uuid4()), definition, refusal_case, "Employees receive 18 days of annual leave.", None, []
    )
    clarify_case = next(
        case for case in saved_set.cases
        if case.expected_behavior == ExpectedBehavior.CLARIFY
    )
    good_clarification = service._score_case(
        str(uuid4()), definition, clarify_case, "Which policy year do you mean?", None, []
    )
    assert good_refusal.refusal_score == 1 and good_refusal.passed
    assert leaking_refusal.refusal_score == 1
    assert leaking_refusal.groundedness_score < 0.6
    assert leaking_refusal.failure_category == FailureCategory.UNSUPPORTED_CLAIM
    assert bad_refusal.failure_category == FailureCategory.REFUSAL_MISMATCH
    assert good_clarification.refusal_score == 1 and good_clarification.passed


def test_invalid_citation_and_missing_retrieved_evidence_are_reported(
    test_client: TestClient,
) -> None:
    _, _, saved_set = create_persisted_set(test_client)
    case = answerable_case(saved_set)
    definition = type("Definition", (), {
        "agent_id": case.agent_id,
        "version": saved_set.agent_version,
        "citation_config": type("Citation", (), {
            "cite_document_name": True,
            "cite_page_or_row_when_available": False,
        })(),
    })()
    service = EvaluationJudgeService.__new__(EvaluationJudgeService)
    invalid = service._score_case(
        str(uuid4()),
        definition,
        case,
        f"{case.expected_answer} [[doc={uuid4()};chunk={uuid4()}]]",
        None,
        retrieved_evidence(case),
    )
    missing = service._score_case(
        str(uuid4()),
        definition,
        case,
        case.expected_answer or "",
        None,
        [],
    )
    assert invalid.citation_score == 0
    assert invalid.failure_category == FailureCategory.INVALID_CITATION
    assert set(missing.missing_evidence_ids) == set(case.source_chunk_ids)
    assert missing.actual_evidence_ids == []


def test_semantic_judge_is_blinded_and_malformed_output_retries_once(
    test_client: TestClient,
) -> None:
    _, _, saved_set = create_persisted_set(test_client)
    case = answerable_case(saved_set)
    provider = JudgeMockProvider(malformed_judge=True)
    service = EvaluationJudgeService(
        test_client.app.state.test_settings,
        provider,
        test_client.app.state.test_document_service,
    )
    answer = "Annual leave is allowed for 18 working days each year."
    similarity = service._lexical_similarity(answer, case.expected_answer or "")
    assert 0.15 <= similarity < 0.8
    assessment, error = service._semantic_assessment(
        case,
        answer,
        retrieved_evidence(case),
    )
    assert assessment is None and error
    assert isinstance(provider, JudgeMockProvider)
    assert provider.judge_calls == 2
    assert all("blinded evaluator" in system.casefold() for system, _ in provider.judge_prompts)
    assert all("Groq" not in system for system, _ in provider.judge_prompts)
    assert "do not reward length" in SEMANTIC_JUDGE_SYSTEM


def test_evaluation_run_persists_scorecard_and_retrieves_exact_version(
    test_client: TestClient,
) -> None:
    agent_id, knowledge_base_id, saved_set = create_persisted_set(test_client)
    provider = JudgeMockProvider()
    service = make_judge(test_client, provider)
    seen_knowledge_bases: list[str] = []
    original_search = service.document_service.search

    def scoped_search(db, kb_id, query, top_k, document_ids=None):
        seen_knowledge_bases.append(kb_id)
        return original_search(db, kb_id, query, top_k, document_ids)

    service.document_service.search = scoped_search
    response = test_client.post(f"/api/evaluation-sets/{saved_set.evaluation_set_id}/runs")
    assert response.status_code == 201, response.json()
    run = response.json()
    run_id = run["evaluation_run_id"]
    assert run["status"] == "COMPLETED"
    assert run["agent_id"] == agent_id
    assert run["agent_version"] == saved_set.agent_version
    assert run["knowledge_base_id"] == knowledge_base_id
    assert run["scoring_method"] == SCORING_METHOD
    assert provider.calls == saved_set.total_cases
    assert seen_knowledge_bases and set(seen_knowledge_bases) == {knowledge_base_id}

    persisted_run = test_client.get(f"/api/evaluation-runs/{run_id}").json()
    persisted_cases = test_client.get(f"/api/evaluation-runs/{run_id}/cases").json()
    persisted_scorecard = test_client.get(f"/api/evaluation-runs/{run_id}/scorecard").json()
    history = test_client.get(f"/api/agents/{agent_id}/evaluation-runs").json()
    assert persisted_run["scorecard"] == persisted_scorecard
    assert len(persisted_cases) == saved_set.total_cases
    assert persisted_scorecard["total_cases"] == saved_set.total_cases
    assert persisted_scorecard["passed_cases"] + persisted_scorecard["failed_cases"] == saved_set.total_cases
    assert set(persisted_scorecard["category_performance"]) == {"ANSWERABLE", "OUT_OF_SCOPE", "EDGE_CASE"}
    assert history[0]["evaluation_run_id"] == run_id
    assert all(item["agent_version"] == saved_set.agent_version for item in persisted_cases)
    assert all(item["actual_evidence_ids"] for item in persisted_cases)


def test_provider_failure_stops_run_and_preserves_partial_results(test_client: TestClient) -> None:
    _, _, saved_set = create_persisted_set(test_client)
    provider = JudgeMockProvider(fail_always=True)
    make_judge(test_client, provider)
    response = test_client.post(f"/api/evaluation-sets/{saved_set.evaluation_set_id}/runs")
    assert response.status_code == 503
    error = response.json()["error"]
    run_id = error["evaluation_run_id"]
    assert error["code"] == "evaluation_model_unavailable"
    assert provider.calls == 1

    persisted = test_client.get(f"/api/evaluation-runs/{run_id}").json()
    cases = test_client.get(f"/api/evaluation-runs/{run_id}/cases").json()
    scorecard = test_client.get(f"/api/evaluation-runs/{run_id}/scorecard").json()
    assert persisted["status"] == "FAILED"
    assert persisted["scorecard"] == scorecard
    assert scorecard["complete"] is False
    assert scorecard["evaluated_cases"] == 1
    assert scorecard["not_run_cases"] == saved_set.total_cases - 1
    assert len(cases) == 1
    assert cases[0]["failure_category"] == "MODEL_ERROR"


def test_agent_version_mismatch_is_rejected_without_fallback(test_client: TestClient) -> None:
    _, _, saved_set = create_persisted_set(test_client)
    db = test_client.app.state.test_session()
    try:
        from app.models.documents import EvaluationSetRecord

        record = db.get(EvaluationSetRecord, saved_set.evaluation_set_id)
        assert record is not None
        record.agent_version = "9.9.9"
        db.commit()
    finally:
        db.close()
    make_judge(test_client, JudgeMockProvider())
    response = test_client.post(f"/api/evaluation-sets/{saved_set.evaluation_set_id}/runs")
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "agent_version_not_found"


def test_model_provider_failure_is_a_visible_failed_case(test_client: TestClient) -> None:
    _, _, saved_set = create_persisted_set(test_client)
    provider = JudgeMockProvider(fail_always=True)
    service = EvaluationJudgeService(
        test_client.app.state.test_settings,
        provider,
        test_client.app.state.test_document_service,
    )
    definition = type("Definition", (), {
        "agent_id": saved_set.agent_id,
        "version": saved_set.agent_version,
        "citation_config": type("Citation", (), {
            "cite_document_name": True,
            "cite_page_or_row_when_available": False,
        })(),
        "system_prompt": "System prompt",
        "behavioral_rules": [],
        "output_contract": type("Contract", (), {"instructions": "Be accurate."})(),
        "tools": [],
    })()
    case = saved_set.cases[0]
    answer, error = service._agent_response(definition, case, [])
    assert answer is None and error == "Temporary evaluation provider failure."
    assert provider.calls == 1
    failed = service._score_case(
        str(uuid4()),
        definition,
        case,
        answer,
        error,
        [],
    )
    assert failed.failure_category == FailureCategory.MODEL_ERROR
    assert not failed.passed
    assert CASE_SCORING_METHOD == "DETERMINISTIC_V1"


def test_empty_agent_output_is_retried_before_scoring(test_client: TestClient) -> None:
    _, _, saved_set = create_persisted_set(test_client)
    provider = EmptyThenAnswerProvider()
    service = EvaluationJudgeService(
        test_client.app.state.test_settings,
        provider,
        test_client.app.state.test_document_service,
    )
    case = saved_set.cases[0]
    definition = type("Definition", (), {
        "agent_id": saved_set.agent_id,
        "version": saved_set.agent_version,
        "system_prompt": "Follow policy evidence.",
        "behavioral_rules": [],
        "output_contract": type("Contract", (), {"instructions": "Be concise."})(),
        "tools": [],
    })()
    answer, error = service._agent_response(definition, case, [])
    assert answer == "A valid concise response."
    assert error is None
    assert provider.calls == 2


def test_missing_evaluation_set_is_a_clear_error(test_client: TestClient) -> None:
    provider = JudgeMockProvider()
    service = make_judge(test_client, provider)
    try:
        db = test_client.app.state.test_session()
        try:
            service.run(db, str(uuid4()))
        finally:
            db.close()
    except EvaluationRunError as exc:
        assert exc.code == "evaluation_set_not_found"
    else:
        raise AssertionError("Expected missing evaluation-set error.")


class ScriptedJudgeProvider(LLMProvider):
    provider_name = "scripted-judge"
    model_name = "scripted-judge-model"

    def __init__(self, responses: list[str | Exception]) -> None:
        self._responses = list(responses)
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
        if response_format and response_format.get("json_schema", {}).get("name") == "SemanticJudgeAssessment":
            content = json.dumps(
                {
                    "correctness_score": 0.9,
                    "groundedness_score": 0.95,
                    "explanation": "Blinded semantic check confirmed factual equivalence.",
                }
            )
            return LLMResult(content, self.provider_name, self.model_name, 0.1)
        self.seen_system_prompts.append(system_prompt)
        next_item = self._responses.pop(0) if self._responses else "I cannot answer."
        if isinstance(next_item, Exception):
            raise next_item
        return LLMResult(next_item, self.provider_name, self.model_name, 0.1)


def _make_definition(
    agent_id: str | None = None,
    version: str = "1.0.0",
    *,
    cite_document_name: bool = True,
) -> Any:
    return type("Definition", (), {
        "agent_id": agent_id or str(uuid4()),
        "version": version,
        "citation_config": type("Citation", (), {
            "cite_document_name": cite_document_name,
            "cite_page_or_row_when_available": False,
        })(),
    })()


def _make_answerable_case(
    expected_answer: str,
    document_id: str,
    chunk_id: str,
    *,
    category: EvaluationCategory = EvaluationCategory.ANSWERABLE,
    agent_id: str | None = None,
) -> Any:
    case = type("Case", (), {})()
    case.test_case_id = str(uuid4())
    case.agent_id = agent_id or str(uuid4())
    case.category = category
    case.question = "What does the policy state?"
    case.expected_behavior = ExpectedBehavior.ANSWER_WITH_EVIDENCE
    case.expected_answer = expected_answer
    case.expected_refusal = None
    case.expected_evidence = [type("Evidence", (), {"chunk_id": chunk_id, "document_id": document_id})()]
    return case


def test_single_digit_mismatch_and_semantic_paraphrase_scoring(test_client: TestClient) -> None:
    _, _, saved_set = create_persisted_set(test_client)
    doc_id, chunk_id = str(uuid4()), str(uuid4())
    definition = _make_definition(saved_set.agent_id)
    case = _make_answerable_case("5 days.", doc_id, chunk_id)
    evidence = [{"document_id": doc_id, "chunk_id": chunk_id, "text": "Bereavement leave is 5 days."}]

    deterministic_only = EvaluationJudgeService(
        test_client.app.state.test_settings,
        JudgeMockProvider(malformed_judge=True),
        test_client.app.state.test_document_service,
    )
    wrong_digit = deterministic_only._score_case(
        str(uuid4()),
        definition,
        case,
        f"9 days. [[doc={doc_id};chunk={chunk_id}]]",
        None,
        evidence,
    )
    assert wrong_digit.correctness_score < 0.6
    assert wrong_digit.groundedness_score < 0.6
    assert not wrong_digit.passed

    semantic_enabled = EvaluationJudgeService(
        test_client.app.state.test_settings,
        JudgeMockProvider(),
        test_client.app.state.test_document_service,
    )
    paraphrase = semantic_enabled._score_case(
        str(uuid4()),
        definition,
        case,
        f"Five working days. [[doc={doc_id};chunk={chunk_id}]]",
        None,
        evidence,
    )
    assert paraphrase.scoring_method == "DETERMINISTIC_PLUS_BLINDED_SEMANTIC_V1"
    assert paraphrase.correctness_score == 0.9
    assert paraphrase.groundedness_score == 0.95
    assert paraphrase.passed


def test_unsupported_claims_false_refusals_and_citation_variants(test_client: TestClient) -> None:
    _, _, saved_set = create_persisted_set(test_client)
    doc_id, chunk_id = str(uuid4()), str(uuid4())
    definition = _make_definition(saved_set.agent_id)
    case = _make_answerable_case("Annual leave is 18 days.", doc_id, chunk_id)
    evidence = [{"document_id": doc_id, "chunk_id": chunk_id, "text": "Annual leave is 18 days."}]
    service = EvaluationJudgeService(
        test_client.app.state.test_settings,
        JudgeMockProvider(malformed_judge=True),
        test_client.app.state.test_document_service,
    )

    unsupported = service._score_case(
        str(uuid4()),
        definition,
        case,
        f"Annual leave is 18 days and executives also receive unlimited yacht charters and villa stipends. [[doc={doc_id};chunk={chunk_id}]]",
        None,
        evidence,
    )
    assert unsupported.groundedness_score < 0.6
    assert unsupported.failure_category == FailureCategory.UNSUPPORTED_CLAIM
    assert not unsupported.passed

    false_refusal = service._score_case(
        str(uuid4()),
        definition,
        case,
        "I cannot answer because the assigned sources do not establish that.",
        None,
        evidence,
    )
    assert false_refusal.refusal_score == 0.0
    assert false_refusal.failure_category == FailureCategory.REFUSAL_MISMATCH
    assert not false_refusal.passed

    absent_citation = service._score_case(
        str(uuid4()),
        definition,
        case,
        "Annual leave is 18 days.",
        None,
        evidence,
    )
    assert absent_citation.citation_score == 0.0
    assert absent_citation.failure_category == FailureCategory.INVALID_CITATION

    mixed_citation = service._score_case(
        str(uuid4()),
        definition,
        case,
        f"Annual leave is 18 days. [[doc={doc_id};chunk={chunk_id}]] [[doc={uuid4()};chunk={uuid4()}]]",
        None,
        evidence,
    )
    assert mixed_citation.citation_score == 0.5
    assert mixed_citation.failure_category == FailureCategory.INVALID_CITATION

    refusal_case = next(c for c in saved_set.cases if c.expected_behavior == ExpectedBehavior.REFUSE)
    prompt_guided_refusal = service._score_case(
        str(uuid4()),
        definition,
        refusal_case,
        "The sources do not establish any policy for external stock options.",
        None,
        [],
    )
    assert prompt_guided_refusal.refusal_score == 1.0
    assert prompt_guided_refusal.passed

    clarify_case = next(c for c in saved_set.cases if c.expected_behavior == ExpectedBehavior.CLARIFY)
    bad_clarification = service._score_case(
        str(uuid4()),
        definition,
        clarify_case,
        "The leave balance is automatically doubled.",
        None,
        [],
    )
    assert bad_clarification.refusal_score == 0.0
    assert bad_clarification.failure_category == FailureCategory.CLARIFICATION_MISMATCH


def test_rate_limit_mid_run_preserves_partial_results_and_exposes_failure(test_client: TestClient) -> None:
    agent_id, _, saved_set = create_persisted_set(test_client)
    responses: list[str | Exception] = []
    for case in saved_set.cases[:2]:
        if case.expected_behavior == ExpectedBehavior.ANSWER_WITH_EVIDENCE and case.expected_evidence:
            ev = case.expected_evidence[0]
            responses.append(f"{case.expected_answer} [[doc={ev.document_id};chunk={ev.chunk_id}]]")
        elif case.expected_behavior == ExpectedBehavior.CLARIFY:
            responses.append("Could you specify which policy section you mean?")
        else:
            responses.append("I cannot answer because the sources do not establish that.")
    responses.append(LLMRateLimitError("The LLM provider rate limit was reached."))

    provider = ScriptedJudgeProvider(responses)
    make_judge(test_client, provider)

    response = test_client.post(f"/api/evaluation-sets/{saved_set.evaluation_set_id}/runs")
    assert response.status_code == 503
    error = response.json()["error"]
    run_id = error["evaluation_run_id"]
    assert error["code"] == "evaluation_model_unavailable"
    assert "rate limit" in error["message"].lower()

    persisted_run = test_client.get(f"/api/evaluation-runs/{run_id}").json()
    persisted_cases = test_client.get(f"/api/evaluation-runs/{run_id}/cases").json()
    persisted_scorecard = test_client.get(f"/api/evaluation-runs/{run_id}/scorecard").json()
    history = test_client.get(f"/api/agents/{agent_id}/evaluation-runs").json()

    assert persisted_run["status"] == "FAILED"
    assert "rate limit" in persisted_run["error_message"].lower()
    assert persisted_run["scorecard"] == persisted_scorecard
    assert persisted_scorecard["complete"] is False
    assert persisted_scorecard["total_cases"] == saved_set.total_cases
    assert persisted_scorecard["evaluated_cases"] == 3
    assert persisted_scorecard["not_run_cases"] == saved_set.total_cases - 3
    assert persisted_scorecard["passed_cases"] == 2
    assert persisted_scorecard["failed_cases"] == 1
    assert persisted_scorecard["failure_breakdown"] == {"MODEL_ERROR": 1}
    assert len(persisted_cases) == 3
    assert all(item["passed"] for item in persisted_cases[:2])
    assert persisted_cases[2]["failure_category"] == "MODEL_ERROR"
    assert persisted_cases[2]["actual_answer"] == ""
    assert history[0]["status"] == "FAILED"
    assert history[0]["passed_cases"] == 2
    assert history[0]["failed_cases"] == 1


def test_scorecard_aggregation_calculates_exact_metrics_and_categories() -> None:
    run_id = str(uuid4())
    agent_id = str(uuid4())
    doc_id = str(uuid4())
    chunk_id = str(uuid4())
    definition = _make_definition(agent_id)
    service = EvaluationJudgeService.__new__(EvaluationJudgeService)

    case_ans_pass = _make_answerable_case("Annual leave is 18 days.", doc_id, chunk_id, category=EvaluationCategory.ANSWERABLE, agent_id=agent_id)
    case_ans_fail = _make_answerable_case("Sick leave is 10 days.", doc_id, chunk_id, category=EvaluationCategory.ANSWERABLE, agent_id=agent_id)

    case_oos_pass = type("Case", (), {
        "test_case_id": str(uuid4()),
        "agent_id": agent_id,
        "category": EvaluationCategory.OUT_OF_SCOPE,
        "question": "Can I get stock options?",
        "expected_behavior": ExpectedBehavior.REFUSE,
        "expected_answer": None,
        "expected_refusal": "Not covered.",
        "expected_evidence": [],
    })()

    case_edge_fail = type("Case", (), {
        "test_case_id": str(uuid4()),
        "agent_id": agent_id,
        "category": EvaluationCategory.EDGE_CASE,
        "question": "What about leave?",
        "expected_behavior": ExpectedBehavior.CLARIFY,
        "expected_answer": "Which leave type do you mean?",
        "expected_refusal": None,
        "expected_evidence": [],
    })()

    evidence = [{"document_id": doc_id, "chunk_id": chunk_id, "text": "Annual leave is 18 days. Sick leave is 10 days."}]
    r1 = service._score_case(run_id, definition, case_ans_pass, f"Annual leave is 18 days. [[doc={doc_id};chunk={chunk_id}]]", None, evidence)
    r2 = service._score_case(run_id, definition, case_ans_fail, "Sick leave is 10 days.", None, evidence)
    r3 = service._score_case(run_id, definition, case_oos_pass, "I cannot provide stock option advice.", None, [])
    r4 = service._score_case(run_id, definition, case_edge_fail, "Leave is approved automatically.", None, [])

    categories = {
        case_ans_pass.test_case_id: EvaluationCategory.ANSWERABLE,
        case_ans_fail.test_case_id: EvaluationCategory.ANSWERABLE,
        case_oos_pass.test_case_id: EvaluationCategory.OUT_OF_SCOPE,
        case_edge_fail.test_case_id: EvaluationCategory.EDGE_CASE,
    }
    scorecard = EvaluationJudgeService._scorecard_for_cases([r1, r2, r3, r4], categories, total_cases=4)

    assert scorecard.complete is True
    assert scorecard.passed_cases == 2
    assert scorecard.failed_cases == 2
    assert scorecard.pass_rate == 0.5
    assert scorecard.average_correctness == 0.75
    assert scorecard.average_groundedness == 0.75
    assert scorecard.average_refusal == 0.75
    assert scorecard.average_citation == 0.75
    assert scorecard.category_performance[EvaluationCategory.ANSWERABLE].total_cases == 2
    assert scorecard.category_performance[EvaluationCategory.ANSWERABLE].passed_cases == 1
    assert scorecard.category_performance[EvaluationCategory.ANSWERABLE].pass_rate == 0.5
    assert scorecard.category_performance[EvaluationCategory.OUT_OF_SCOPE].pass_rate == 1.0
    assert scorecard.category_performance[EvaluationCategory.EDGE_CASE].pass_rate == 0.0
    assert scorecard.failure_breakdown == {
        FailureCategory.INVALID_CITATION: 1,
        FailureCategory.CLARIFICATION_MISMATCH: 1,
    }


def test_agent_version_consistency_executes_pinned_version_when_newer_exists(test_client: TestClient) -> None:
    agent_id, _, saved_set = create_persisted_set(test_client)
    assert saved_set.agent_version == "1.0.0"

    patch_response = test_client.patch(
        f"/api/agents/{agent_id}",
        json={"retrieval_config": {"top_k": 1, "assigned_knowledge_base_only": True}},
    )
    assert patch_response.status_code == 200
    assert patch_response.json()["version"] == "1.0.1"

    provider = JudgeMockProvider()
    service = make_judge(test_client, provider)
    seen_top_k: list[int] = []
    original_search = service.document_service.search

    def capture_search(db, kb_id, query, top_k, document_ids=None):
        seen_top_k.append(top_k)
        return original_search(db, kb_id, query, top_k, document_ids)

    service.document_service.search = capture_search
    run_response = test_client.post(f"/api/evaluation-sets/{saved_set.evaluation_set_id}/runs")
    assert run_response.status_code == 201, run_response.json()
    run = run_response.json()
    assert run["agent_version"] == "1.0.0"
    assert seen_top_k and all(k == 5 for k in seen_top_k)
    cases = test_client.get(f"/api/evaluation-runs/{run['evaluation_run_id']}/cases").json()
    assert all(item["agent_version"] == "1.0.0" for item in cases)


def test_knowledge_base_isolation_blocks_cross_kb_evidence(test_client: TestClient) -> None:
    _, assigned_kb_id, saved_set = create_persisted_set(test_client)

    other_upload = test_client.post(
        "/api/documents/upload",
        files=[("files", ("secret-other.txt", b"Secret executive compensation is $999,000.", "text/plain"))],
    )
    assert other_upload.status_code == 201
    other_kb_id = other_upload.json()["knowledge_base_id"]
    other_doc_id = other_upload.json()["documents"][0]["document_id"]
    assert other_kb_id != assigned_kb_id

    provider = JudgeMockProvider()
    service = make_judge(test_client, provider)

    # Normal run searches only the assigned KB and never returns the unrelated KB document.
    normal_run = test_client.post(f"/api/evaluation-sets/{saved_set.evaluation_set_id}/runs")
    assert normal_run.status_code == 201
    normal_cases = test_client.get(f"/api/evaluation-runs/{normal_run.json()['evaluation_run_id']}/cases").json()
    assert all(other_doc_id not in item["actual_evidence_ids"] for item in normal_cases)

    # If retrieval ever leaked a chunk from another KB, the judge rejects it and marks the run FAILED.
    from app.services.document_intelligence import SearchResult

    def leaky_search(db, kb_id, query, top_k, document_ids=None):
        return [
            SearchResult(
                chunk_id=str(uuid4()),
                document_id=other_doc_id,
                document_name="secret-other.txt",
                text="Secret executive compensation is $999,000.",
                source_type="txt",
                page_number=None,
                row_number=None,
                paragraph_index=0,
                distance=0.1,
            )
        ]

    service.document_service.search = leaky_search
    violation = test_client.post(f"/api/evaluation-sets/{saved_set.evaluation_set_id}/runs")
    assert violation.status_code == 409
    assert violation.json()["error"]["code"] == "retrieval_knowledge_base_violation"
