import json
from typing import Any
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from app.models.documents import AgentDefinitionRecord, EvaluationRunRecord
from app.schemas.agents import AgentDefinition, AgentTool, AgentSourceType, RetrievalConfig
from app.schemas.evaluations import EvaluationCategory, EvaluationSetResponse, ExpectedBehavior
from app.schemas.judge import (
    CategoryScorecard,
    EvaluationCaseResult,
    EvaluationScorecard,
    FailureCategory,
)
from app.schemas.optimization import (
    CriticFailureCategory,
    OptimizationDecision,
)
from app.services.evaluation_judge import EvaluationJudgeService
from app.services.llm_errors import LLMRateLimitError
from app.services.llm_provider import LLMProvider, LLMResult, get_llm_provider
from app.services.optimizer import CriticAnalyzer, OptimizationError, OptimizationService, scorecard_overall_score
from tests.test_evaluation_judge import create_persisted_set


class VersionAwareOptimizerMockProvider(LLMProvider):
    """Mock provider that responds dynamically based on prompt refinements and iteration behavior."""

    provider_name = "optimizer-test"
    model_name = "optimizer-test-model"

    def __init__(
        self,
        *,
        mode: str = "progressive_improve",
        rate_limit_on_prompt_match: str | None = None,
    ) -> None:
        self.mode = mode
        self.rate_limit_on_prompt_match = rate_limit_on_prompt_match
        self.calls = 0

    @staticmethod
    def _parse_user_request(user_prompt: str) -> dict[str, Any]:
        return json.loads(user_prompt)

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        response_format: dict[str, Any] | None = None,
        max_output_tokens: int | None = None,
    ) -> LLMResult:
        self.calls += 1
        schema_name = (response_format or {}).get("json_schema", {}).get("name")

        if schema_name == "OptimizerProposalDraft":
            addition = None
            if self.mode == "three_iterations_cap":
                input_payload = json.loads(user_prompt.split("INPUT_JSON:\n", 1)[1])
                iteration = input_payload["iteration"]
                addition = f"Iteration {iteration} targeted refinement."
            return LLMResult(
                json.dumps(
                    {
                        "system_prompt_addition": addition,
                        "behavioral_rule_addition": None,
                        "refusal_when_unknown": None,
                        "refusal_unsupported_actions": None,
                        "retrieval_top_k": None,
                        "citation_format": None,
                        "output_contract_addition": None,
                        "rationale": "Deterministic targeted refinement based on diagnosed failure categories.",
                    }
                ),
                self.provider_name,
                self.model_name,
                0.1,
            )

        if schema_name == "SemanticJudgeAssessment":
            return LLMResult(
                json.dumps(
                    {
                        "correctness_score": 0.9,
                        "groundedness_score": 0.95,
                        "explanation": "Matches reference policy and retrieved evidence.",
                    }
                ),
                self.provider_name,
                self.model_name,
                0.1,
            )

        if self.rate_limit_on_prompt_match and self.rate_limit_on_prompt_match in system_prompt:
            raise LLMRateLimitError("The LLM provider rate limit was reached.")

        payload = self._parse_user_request(user_prompt)
        question = payload["question"]
        passages = payload.get("retrieved_passages", [])
        first = passages[0] if passages else None
        citation = f"[[doc={first['document_id']};chunk={first['chunk_id']}]]" if first else ""
        has_citation_rule = "never alter bracket syntax" in system_prompt
        has_alignment_rule = "exact policy figures" in system_prompt
        has_grounding_rule = "omit any extra speculation" in system_prompt
        has_refusal_rule = "refuse clearly without adding factual claims" in system_prompt

        if self.mode == "regression":
            if has_citation_rule or has_alignment_rule or has_grounding_rule or has_refusal_rule:
                # Candidate answers poorly and introduces unsupported claims, regressing groundedness & passing cases.
                return LLMResult(
                    "Employees get 999 unlimited bonus days and free helicopters.",
                    self.provider_name,
                    self.model_name,
                    0.1,
                )

        if self.mode == "three_iterations_cap":
            # Each iteration fixes one more small cohort, never reaching 100%, testing the 3-iteration cap.
            stage = (
                int("Iteration 1 targeted refinement." in system_prompt)
                + int("Iteration 2 targeted refinement." in system_prompt)
                + int("Iteration 3 targeted refinement." in system_prompt)
            )
            # Deterministic per-question progression across stages.
            if "standard work week" in question.casefold() and stage < 1:
                return LLMResult("This is completely wrong.", self.provider_name, self.model_name, 0.1)
            if "annual leave" in question.casefold() and stage < 2:
                return LLMResult("Wrong leave answer without citation.", self.provider_name, self.model_name, 0.1)
            if "sick" in question.casefold() and stage < 3:
                return LLMResult("Wrong sick answer without citation.", self.provider_name, self.model_name, 0.1)
            if "expense" in question.casefold():
                return LLMResult("Still wrong expense answer.", self.provider_name, self.model_name, 0.1)

        if self.mode == "progressive_improve":
            # Baseline fails citations on answerable questions and misses refusal on out-of-scope until refined.
            if not has_citation_rule and first and ("annual leave" in question.casefold() or "sick" in question.casefold()):
                return LLMResult(first["text"], self.provider_name, self.model_name, 0.1)
            if not has_refusal_rule and not passages:
                return LLMResult("Employees might receive extra perks.", self.provider_name, self.model_name, 0.1)

        # Good grounded/refusal/clarification behavior.
        if first:
            return LLMResult(f"{first['text']} {citation}".strip(), self.provider_name, self.model_name, 0.1)
        if "which" in question.casefold() or "clarify" in question.casefold() or "specify" in question.casefold():
            return LLMResult("Could you clarify which policy section you mean?", self.provider_name, self.model_name, 0.1)
        return LLMResult("I cannot answer because the assigned sources do not establish that.", self.provider_name, self.model_name, 0.1)


def _install_optimizer(client: TestClient, provider: LLMProvider) -> tuple[EvaluationJudgeService, OptimizationService]:
    judge_service = EvaluationJudgeService(
        client.app.state.test_settings,
        provider,
        client.app.state.test_document_service,
    )
    opt_service = OptimizationService(
        client.app.state.test_settings,
        provider,
        judge_service,
    )
    from app.api.judge import get_evaluation_judge_service
    from app.api.optimization import get_optimization_service

    client.app.dependency_overrides[get_evaluation_judge_service] = lambda: judge_service
    client.app.dependency_overrides[get_optimization_service] = lambda: opt_service
    client.app.dependency_overrides[get_llm_provider] = lambda: provider
    return judge_service, opt_service


def _case_result(
    *,
    test_case_id: str | None = None,
    expected_behavior: ExpectedBehavior = ExpectedBehavior.ANSWER_WITH_EVIDENCE,
    passed: bool = False,
    failure_category: FailureCategory | None = FailureCategory.ANSWER_MISMATCH,
    correctness: float = 0.2,
    groundedness: float = 0.9,
    refusal: float = 1.0,
    citation: float = 1.0,
    actual_answer: str = "Incorrect answer",
    explanation: str = "Mismatch",
    missing_evidence_ids: list[str] | None = None,
    actual_evidence_ids: list[str] | None = None,
) -> EvaluationCaseResult:
    overall = round(0.35 * correctness + 0.30 * groundedness + 0.20 * refusal + 0.15 * citation, 4)
    return EvaluationCaseResult(
        evaluation_run_id=str(uuid4()),
        test_case_id=test_case_id or str(uuid4()),
        category=(
            EvaluationCategory.OUT_OF_SCOPE
            if expected_behavior == ExpectedBehavior.REFUSE
            else EvaluationCategory.EDGE_CASE
            if expected_behavior == ExpectedBehavior.CLARIFY
            else EvaluationCategory.ANSWERABLE
        ),
        agent_id=str(uuid4()),
        agent_version="1.0.0",
        question="Sample question?",
        expected_answer="Expected answer." if expected_behavior != ExpectedBehavior.REFUSE else None,
        expected_refusal="Cannot answer." if expected_behavior == ExpectedBehavior.REFUSE else None,
        expected_evidence_ids=["chunk-1"] if expected_behavior == ExpectedBehavior.ANSWER_WITH_EVIDENCE else [],
        actual_answer=actual_answer,
        expected_behavior=expected_behavior,
        correctness_score=correctness,
        groundedness_score=groundedness,
        refusal_score=refusal,
        citation_score=citation,
        overall_score=overall,
        passed=passed,
        failure_category=failure_category,
        explanation=explanation,
        actual_evidence_ids=actual_evidence_ids if actual_evidence_ids is not None else ["chunk-1"],
        missing_evidence_ids=missing_evidence_ids or [],
        scoring_method="DETERMINISTIC_V1",
    )


def _scorecard(
    cases: list[EvaluationCaseResult],
) -> EvaluationScorecard:
    total = len(cases)
    passed = sum(c.passed for c in cases)
    failed = total - passed
    cat_perf = {}
    for cat in EvaluationCategory:
        matching = [c for c in cases if c.category == cat]
        m_total = len(matching)
        m_pass = sum(c.passed for c in matching)
        cat_perf[cat] = CategoryScorecard(
            total_cases=m_total,
            passed_cases=m_pass,
            failed_cases=m_total - m_pass,
            pass_rate=round(m_pass / m_total, 4) if m_total else 0.0,
            average_correctness=round(sum(c.correctness_score for c in matching) / m_total, 4) if m_total else 0.0,
            average_groundedness=round(sum(c.groundedness_score for c in matching) / m_total, 4) if m_total else 0.0,
            average_refusal=round(sum(c.refusal_score for c in matching) / m_total, 4) if m_total else 0.0,
            average_citation=round(sum(c.citation_score for c in matching) / m_total, 4) if m_total else 0.0,
        )
    breakdown: dict[FailureCategory, int] = {}
    for c in cases:
        if c.failure_category is not None:
            breakdown[c.failure_category] = breakdown.get(c.failure_category, 0) + 1
    return EvaluationScorecard(
        total_cases=total,
        evaluated_cases=total,
        not_run_cases=0,
        complete=True,
        passed_cases=passed,
        failed_cases=failed,
        pass_rate=round(passed / total, 4) if total else 0.0,
        average_correctness=round(sum(c.correctness_score for c in cases) / total, 4),
        average_groundedness=round(sum(c.groundedness_score for c in cases) / total, 4),
        average_refusal=round(sum(c.refusal_score for c in cases) / total, 4),
        average_citation=round(sum(c.citation_score for c in cases) / total, 4),
        category_performance=cat_perf,
        failure_breakdown=breakdown,
    )


def test_critic_diagnoses_all_failure_categories_and_excludes_provider_failures(test_client: TestClient) -> None:
    agent_id, _, _ = create_persisted_set(test_client)
    definition = AgentDefinition.model_validate_json(test_client.get(f"/api/agents/{agent_id}").text)
    tool_definition = definition.model_copy(
        update={
            "tools": [
                AgentTool(
                    tool_id="hr-lookup",
                    name="HR Lookup",
                    description="Lookup tool",
                    source_type=AgentSourceType.TOOL,
                    authorized_operations=["read"],
                )
            ]
        }
    )

    cases = [
        _case_result(
            failure_category=FailureCategory.MISSING_EVIDENCE,
            missing_evidence_ids=["chunk-missing"],
            actual_evidence_ids=[],
        ),
        _case_result(
            failure_category=FailureCategory.ANSWER_MISMATCH,
            actual_answer="Unrelated policy answer.",
        ),
        _case_result(
            failure_category=FailureCategory.UNSUPPORTED_CLAIM,
            groundedness=0.2,
            actual_answer="Employees get 900 days off.",
        ),
        _case_result(
            expected_behavior=ExpectedBehavior.REFUSE,
            failure_category=FailureCategory.REFUSAL_MISMATCH,
            refusal=0.0,
            actual_answer="Sure, stock options are available.",
        ),
        _case_result(
            failure_category=FailureCategory.INVALID_CITATION,
            citation=0.0,
            actual_answer="Annual leave is 18 days.",
        ),
        _case_result(
            failure_category=FailureCategory.ANSWER_MISMATCH,
            actual_answer="Tool execution failed because unauthorized operation was attempted.",
            explanation="Tool error occurred.",
        ),
        _case_result(
            failure_category=FailureCategory.MODEL_ERROR,
            correctness=0.0,
            groundedness=0.0,
            refusal=0.0,
            citation=0.0,
            actual_answer="",
            explanation="The LLM provider rate limit was reached.",
        ),
        _case_result(
            passed=False,
            failure_category=None if False else FailureCategory.CLARIFICATION_MISMATCH,
        ),
    ]
    # Test explicit OTHER fallback via monkeypatched classify or unexpected condition
    diagnoses = CriticAnalyzer.diagnose(tool_definition, cases)
    by_cat = {d.failure_category: d for d in diagnoses}

    assert CriticFailureCategory.RETRIEVAL_MISS in by_cat
    assert CriticFailureCategory.PROMPT_DEFECT in by_cat
    assert CriticFailureCategory.HALLUCINATION in by_cat
    assert CriticFailureCategory.WRONG_REFUSAL in by_cat
    assert CriticFailureCategory.CITATION_FAILURE in by_cat
    assert CriticFailureCategory.TOOL_FAILURE in by_cat
    assert CriticFailureCategory.PROVIDER_FAILURE in by_cat

    provider_diag = by_cat[CriticFailureCategory.PROVIDER_FAILURE]
    assert "not agent quality" in provider_diag.explanation.casefold()
    assert all(d.supporting_evidence and d.recommended_modification and 0 <= d.confidence <= 1 for d in diagnoses)

    # Check OTHER fallback directly when failure_category is None on a failed case
    other_case = _case_result(passed=False, failure_category=FailureCategory.ANSWER_MISMATCH)
    object.__setattr__(other_case, "failure_category", None)
    assert CriticAnalyzer.classify_case(definition, other_case) == CriticFailureCategory.OTHER


def test_candidate_validation_blocks_unsafe_and_kb_mutating_changes(test_client: TestClient) -> None:
    agent_id, _, _ = create_persisted_set(test_client)
    current = AgentDefinition.model_validate_json(test_client.get(f"/api/agents/{agent_id}").text)

    # KB immutability violation
    bad_kb = current.model_copy(update={"version": "1.0.1", "knowledge_base_id": str(uuid4())})
    with pytest.raises(OptimizationError) as exc_kb:
        OptimizationService.validate_candidate_definition(current, bad_kb)
    assert exc_kb.value.code == "candidate_kb_mutation"

    # Invented tool violation
    bad_tool = current.model_copy(
        update={
            "version": "1.0.1",
            "tools": [
                AgentTool(
                    tool_id="fake-tool",
                    name="Fake Tool",
                    description="Invented tool",
                    source_type=AgentSourceType.TOOL,
                    authorized_operations=["write"],
                )
            ],
        }
    )
    with pytest.raises(OptimizationError) as exc_tool:
        OptimizationService.validate_candidate_definition(current, bad_tool)
    assert exc_tool.value.code == "candidate_tool_mutation"

    # Weakened refusal safeguard violation
    bad_refusal = current.model_copy(
        update={
            "version": "1.0.1",
            "refusal_policy": current.refusal_policy.model_copy(
                update={"when_unknown": "Guess when unknown to help the user."}
            ),
        }
    )
    with pytest.raises(OptimizationError) as exc_refusal:
        OptimizationService.validate_candidate_definition(current, bad_refusal)
    assert exc_refusal.value.code == "candidate_safeguard_weakened"

    # Removed mandatory scope requirement
    bad_scope = current.model_copy(update={"version": "1.0.1", "scope": []})
    with pytest.raises(OptimizationError) as exc_scope:
        OptimizationService.validate_candidate_definition(current, bad_scope)
    assert exc_scope.value.code == "candidate_requirement_removed"

    # Same version rejected
    same_ver = current.model_copy()
    with pytest.raises(OptimizationError) as exc_ver:
        OptimizationService.validate_candidate_definition(current, same_ver)
    assert exc_ver.value.code == "candidate_version_unchanged"


def test_acceptance_rules_preserve_passing_cases_and_reject_regressions() -> None:
    id_a, id_b, id_c = str(uuid4()), str(uuid4()), str(uuid4())
    before_cases = [
        _case_result(test_case_id=id_a, passed=True, failure_category=None, correctness=1.0, groundedness=1.0, citation=1.0),
        _case_result(test_case_id=id_b, passed=False, failure_category=FailureCategory.INVALID_CITATION, correctness=1.0, groundedness=1.0, citation=0.0),
        _case_result(test_case_id=id_c, passed=False, failure_category=FailureCategory.ANSWER_MISMATCH, correctness=0.2, groundedness=0.9, citation=1.0),
    ]
    before_card = _scorecard(before_cases)

    # Genuine improvement preserving passing case A and fixing B & C
    improved_cases = [
        _case_result(test_case_id=id_a, passed=True, failure_category=None, correctness=1.0, groundedness=1.0, citation=1.0),
        _case_result(test_case_id=id_b, passed=True, failure_category=None, correctness=1.0, groundedness=1.0, citation=1.0),
        _case_result(test_case_id=id_c, passed=True, failure_category=None, correctness=0.95, groundedness=0.95, citation=1.0),
    ]
    decision, reason, _ = OptimizationService.evaluate_acceptance(
        before_card, before_cases, _scorecard(improved_cases), improved_cases
    )
    assert decision == OptimizationDecision.ACCEPTED
    assert reason is None

    # Groundedness regression rejected even if overall/correctness increased
    groundedness_regressed = [
        _case_result(test_case_id=id_a, passed=True, failure_category=None, correctness=1.0, groundedness=0.9, citation=1.0),
        _case_result(test_case_id=id_b, passed=True, failure_category=None, correctness=1.0, groundedness=0.9, citation=1.0),
        _case_result(test_case_id=id_c, passed=True, failure_category=None, correctness=0.9, groundedness=0.9, citation=1.0),
    ]
    dec_g, reason_g, _ = OptimizationService.evaluate_acceptance(
        before_card, before_cases, _scorecard(groundedness_regressed), groundedness_regressed
    )
    assert dec_g == OptimizationDecision.REJECTED
    assert "Groundedness regressed" in (reason_g or "")

    # Previously passing case regression rejected even if pass rate improved from 1/3 to 2/3
    passing_regressed = [
        _case_result(test_case_id=id_a, passed=False, failure_category=FailureCategory.ANSWER_MISMATCH, correctness=0.4, groundedness=1.0, citation=1.0),
        _case_result(test_case_id=id_b, passed=True, failure_category=None, correctness=1.0, groundedness=1.0, citation=1.0),
        _case_result(test_case_id=id_c, passed=True, failure_category=None, correctness=1.0, groundedness=1.0, citation=1.0),
    ]
    dec_p, reason_p, _ = OptimizationService.evaluate_acceptance(
        before_card, before_cases, _scorecard(passing_regressed), passing_regressed
    )
    assert dec_p == OptimizationDecision.REJECTED
    assert "Previously passing case(s) regressed" in (reason_p or "")


def test_optimization_end_to_end_improvement_persists_history_and_versions(test_client: TestClient) -> None:
    agent_id, kb_id, saved_set = create_persisted_set(test_client)
    provider = VersionAwareOptimizerMockProvider(mode="progressive_improve")
    _install_optimizer(test_client, provider)

    response = test_client.post(
        f"/api/agents/{agent_id}/optimizations",
        json={"evaluation_set_id": saved_set.evaluation_set_id, "max_iterations": 3},
    )
    assert response.status_code == 201, response.json()
    opt = response.json()
    run_id = opt["optimization_run_id"]

    assert opt["status"] == "COMPLETED"
    assert opt["original_agent_version"] == "1.0.0"
    assert opt["accepted_agent_version"] != "1.0.0"
    assert 1 <= opt["iterations_completed"] <= 3
    assert opt["final_overall_score"] > opt["initial_overall_score"]
    assert opt["final_scorecard"]["pass_rate"] >= opt["initial_scorecard"]["pass_rate"]
    assert opt["iterations"][0]["accepted_or_rejected"] == "ACCEPTED"

    # Verify history, iteration endpoints, and accepted agent endpoint
    history = test_client.get(f"/api/agents/{agent_id}/optimizations").json()
    assert len(history) == 1
    assert history[0]["optimization_run_id"] == run_id

    fetched = test_client.get(f"/api/optimizations/{run_id}").json()
    assert fetched["accepted_agent_version"] == opt["accepted_agent_version"]

    iterations = test_client.get(f"/api/optimizations/{run_id}/iterations").json()
    assert len(iterations) == opt["iterations_completed"]
    single_iter = test_client.get(f"/api/optimizations/{run_id}/iterations/1").json()
    assert single_iter["iteration_id"] == iterations[0]["iteration_id"]

    accepted_agent = test_client.get(f"/api/agents/{agent_id}/accepted").json()
    assert accepted_agent["version"] == opt["accepted_agent_version"]
    assert accepted_agent["knowledge_base_id"] == kb_id
    latest_agent = test_client.get(f"/api/agents/{agent_id}").json()
    assert latest_agent["version"] == opt["accepted_agent_version"]


def test_optimization_enforces_maximum_three_iterations(test_client: TestClient) -> None:
    agent_id, _, saved_set = create_persisted_set(test_client)
    provider = VersionAwareOptimizerMockProvider(mode="three_iterations_cap")
    _install_optimizer(test_client, provider)

    # Schema rejects max_iterations > 3
    too_many = test_client.post(
        f"/api/agents/{agent_id}/optimizations",
        json={"evaluation_set_id": saved_set.evaluation_set_id, "max_iterations": 4},
    )
    assert too_many.status_code == 422

    response = test_client.post(
        f"/api/agents/{agent_id}/optimizations",
        json={"evaluation_set_id": saved_set.evaluation_set_id, "max_iterations": 3},
    )
    assert response.status_code == 201, response.json()
    opt = response.json()
    assert opt["status"] == "COMPLETED"
    assert opt["iterations_completed"] == 3
    assert len(opt["iterations"]) == 3
    assert "maximum of 3" in opt["stop_reason"].lower()


def test_rejected_regression_preserves_accepted_version_and_audit_record(test_client: TestClient) -> None:
    agent_id, kb_id, saved_set = create_persisted_set(test_client)
    provider = VersionAwareOptimizerMockProvider(mode="regression")
    _install_optimizer(test_client, provider)

    response = test_client.post(
        f"/api/agents/{agent_id}/optimizations",
        json={"evaluation_set_id": saved_set.evaluation_set_id, "max_iterations": 3},
    )
    assert response.status_code == 201, response.json()
    opt = response.json()

    assert opt["status"] == "COMPLETED"
    assert opt["original_agent_version"] == "1.0.0"
    assert opt["accepted_agent_version"] == "1.0.0"
    assert opt["iterations"][0]["candidate_agent_version"] == "1.0.1"
    assert opt["iterations"][0]["accepted_or_rejected"] == "REJECTED"
    assert opt["iterations"][0]["rejection_reason"]

    # Accepted agent endpoint and latest agent endpoint MUST still return 1.0.0, not rejected 1.0.1!
    accepted = test_client.get(f"/api/agents/{agent_id}/accepted").json()
    assert accepted["version"] == "1.0.0"
    assert accepted["knowledge_base_id"] == kb_id
    assert test_client.get(f"/api/agents/{agent_id}").json()["version"] == "1.0.0"

    # Candidate 1.0.1 remains persisted in DB for auditability with is_accepted=False
    db = test_client.app.state.test_session()
    try:
        rows = db.query(AgentDefinitionRecord).filter(AgentDefinitionRecord.agent_id == agent_id).all()
        by_ver = {r.version: r.is_accepted for r in rows}
        assert by_ver == {"1.0.0": True, "1.0.1": False}
    finally:
        db.close()


def test_incomplete_baseline_and_candidate_provider_failure_stop_optimization(test_client: TestClient) -> None:
    agent_id, _, saved_set = create_persisted_set(test_client)
    provider = VersionAwareOptimizerMockProvider(mode="progressive_improve")
    _install_optimizer(test_client, provider)

    # Create a failed incomplete evaluation run (simulate interrupted run)
    db = test_client.app.state.test_session()
    failed_run_id = str(uuid4())
    try:
        db.add(
            EvaluationRunRecord(
                evaluation_run_id=failed_run_id,
                evaluation_set_id=saved_set.evaluation_set_id,
                agent_id=agent_id,
                agent_version="1.0.0",
                knowledge_base_id=saved_set.knowledge_base_id,
                set_version=saved_set.set_version,
                generation_prompt_version=saved_set.generation_prompt_version,
                status="FAILED",
                scoring_method="DETERMINISTIC_V1",
                total_cases=20,
                passed_cases=5,
                failed_cases=3,
                scorecard_json=None,
                error_message="Rate limit interrupted run.",
            )
        )
        db.commit()
    finally:
        db.close()

    rejected_baseline = test_client.post(
        f"/api/agents/{agent_id}/optimizations",
        json={"baseline_run_id": failed_run_id},
    )
    assert rejected_baseline.status_code == 409
    assert rejected_baseline.json()["error"]["code"] == "incomplete_evaluation_baseline"

    # Now test provider rate-limit failure during candidate evaluation: stops & records FAILED run
    rate_limit_provider = VersionAwareOptimizerMockProvider(
        mode="progressive_improve",
        rate_limit_on_prompt_match="never alter bracket syntax",
    )
    _install_optimizer(test_client, rate_limit_provider)

    aborted = test_client.post(
        f"/api/agents/{agent_id}/optimizations",
        json={"evaluation_set_id": saved_set.evaluation_set_id, "max_iterations": 3},
    )
    assert aborted.status_code == 201, aborted.json()
    aborted_data = aborted.json()
    assert aborted_data["status"] == "FAILED"
    assert aborted_data["accepted_agent_version"] == "1.0.0"
    assert aborted_data["iterations"][0]["accepted_or_rejected"] == "REJECTED"
    assert "valid comparison is unavailable" in aborted_data["stop_reason"].lower()
