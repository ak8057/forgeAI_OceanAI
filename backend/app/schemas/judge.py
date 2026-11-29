from datetime import datetime
from enum import StrEnum
from typing import Annotated

from pydantic import Field, model_validator

from app.schemas.evaluations import EvaluationCategory, ExpectedBehavior
from app.schemas.intake import StrictModel


Score = Annotated[float, Field(ge=0, le=1)]


class EvaluationRunStatus(StrEnum):
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


class FailureCategory(StrEnum):
    ANSWER_MISMATCH = "ANSWER_MISMATCH"
    UNSUPPORTED_CLAIM = "UNSUPPORTED_CLAIM"
    REFUSAL_MISMATCH = "REFUSAL_MISMATCH"
    CLARIFICATION_MISMATCH = "CLARIFICATION_MISMATCH"
    INVALID_CITATION = "INVALID_CITATION"
    MISSING_EVIDENCE = "MISSING_EVIDENCE"
    MODEL_ERROR = "MODEL_ERROR"


class EvaluationCaseResult(StrictModel):
    evaluation_run_id: str = Field(min_length=36, max_length=36)
    test_case_id: str = Field(min_length=36, max_length=36)
    category: EvaluationCategory
    agent_id: str = Field(min_length=36, max_length=36)
    agent_version: str = Field(pattern=r"^\d+\.\d+\.\d+$")
    question: str = Field(min_length=1, max_length=4000)
    expected_answer: str | None = Field(max_length=4000)
    expected_refusal: str | None = Field(max_length=4000)
    expected_evidence_ids: list[str] = Field(max_length=100)
    actual_answer: str = Field(max_length=12000)
    expected_behavior: ExpectedBehavior
    correctness_score: Score
    groundedness_score: Score
    refusal_score: Score
    citation_score: Score
    overall_score: Score
    passed: bool
    failure_category: FailureCategory | None
    explanation: str = Field(min_length=1, max_length=4000)
    actual_evidence_ids: list[str] = Field(max_length=100)
    missing_evidence_ids: list[str] = Field(max_length=100)
    scoring_method: str = Field(min_length=1, max_length=120)

    @model_validator(mode="after")
    def passed_state_matches_failure(self) -> "EvaluationCaseResult":
        if self.passed == (self.failure_category is not None):
            raise ValueError("Passed results must not have a failure category; failed results must have one.")
        if set(self.actual_evidence_ids) & set(self.missing_evidence_ids):
            raise ValueError("Retrieved and missing evidence IDs must not overlap.")
        return self


class CategoryScorecard(StrictModel):
    total_cases: int = Field(ge=0)
    passed_cases: int = Field(ge=0)
    failed_cases: int = Field(ge=0)
    pass_rate: Score
    average_correctness: Score
    average_groundedness: Score
    average_refusal: Score
    average_citation: Score


class EvaluationScorecard(StrictModel):
    total_cases: int = Field(ge=0)
    evaluated_cases: int = Field(ge=0)
    not_run_cases: int = Field(ge=0)
    complete: bool
    passed_cases: int = Field(ge=0)
    failed_cases: int = Field(ge=0)
    pass_rate: Score
    average_correctness: Score
    average_groundedness: Score
    average_refusal: Score
    average_citation: Score
    category_performance: dict[EvaluationCategory, CategoryScorecard]
    failure_breakdown: dict[FailureCategory, int]

    @model_validator(mode="after")
    def counts_match_evaluated_cases(self) -> "EvaluationScorecard":
        category_total = sum(item.total_cases for item in self.category_performance.values())
        if self.total_cases != self.evaluated_cases + self.not_run_cases:
            raise ValueError("Total cases must equal evaluated and not-run cases.")
        if self.evaluated_cases != self.passed_cases + self.failed_cases:
            raise ValueError("Evaluated cases must equal passed and failed cases.")
        if self.evaluated_cases != category_total:
            raise ValueError("Category totals must match the evaluated case count.")
        if self.complete != (self.not_run_cases == 0):
            raise ValueError("Scorecard completeness must match the not-run case count.")
        return self


class EvaluationRunResponse(StrictModel):
    evaluation_run_id: str = Field(min_length=36, max_length=36)
    evaluation_set_id: str = Field(min_length=36, max_length=36)
    set_version: int = Field(ge=1)
    generation_prompt_version: str
    agent_id: str = Field(min_length=36, max_length=36)
    agent_version: str = Field(pattern=r"^\d+\.\d+\.\d+$")
    knowledge_base_id: str = Field(min_length=36, max_length=36)
    status: EvaluationRunStatus
    scoring_method: str = Field(min_length=1, max_length=120)
    scorecard: EvaluationScorecard | None
    error_message: str | None
    started_at: datetime
    completed_at: datetime | None

    @model_validator(mode="after")
    def run_state_matches_scorecard(self) -> "EvaluationRunResponse":
        if self.status == EvaluationRunStatus.COMPLETED:
            if self.scorecard is None or not self.scorecard.complete:
                raise ValueError("Completed runs require a complete scorecard.")
        elif self.scorecard is not None and self.scorecard.complete:
            raise ValueError("Non-completed runs must not expose a complete scorecard.")
        return self


class EvaluationRunSummary(StrictModel):
    evaluation_run_id: str = Field(min_length=36, max_length=36)
    evaluation_set_id: str = Field(min_length=36, max_length=36)
    set_version: int = Field(ge=1)
    agent_id: str = Field(min_length=36, max_length=36)
    agent_version: str = Field(pattern=r"^\d+\.\d+\.\d+$")
    status: EvaluationRunStatus
    total_cases: int = Field(ge=0)
    passed_cases: int = Field(ge=0)
    failed_cases: int = Field(ge=0)
    pass_rate: Score
    started_at: datetime
    completed_at: datetime | None


class SemanticJudgeAssessment(StrictModel):
    correctness_score: Score
    groundedness_score: Score
    explanation: str = Field(min_length=1, max_length=2000)
