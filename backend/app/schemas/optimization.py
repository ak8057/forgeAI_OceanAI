from datetime import datetime
from enum import StrEnum
from typing import Annotated

from pydantic import Field, model_validator

from app.schemas.intake import StrictModel
from app.schemas.judge import EvaluationScorecard, Score


class CriticFailureCategory(StrEnum):
    RETRIEVAL_MISS = "RETRIEVAL_MISS"
    PROMPT_DEFECT = "PROMPT_DEFECT"
    HALLUCINATION = "HALLUCINATION"
    WRONG_REFUSAL = "WRONG_REFUSAL"
    CITATION_FAILURE = "CITATION_FAILURE"
    TOOL_FAILURE = "TOOL_FAILURE"
    PROVIDER_FAILURE = "PROVIDER_FAILURE"
    OTHER = "OTHER"


class OptimizationRunStatus(StrEnum):
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


class OptimizationDecision(StrEnum):
    ACCEPTED = "ACCEPTED"
    REJECTED = "REJECTED"


class FailureDiagnosis(StrictModel):
    failure_category: CriticFailureCategory
    affected_test_case_ids: list[str] = Field(min_length=1, max_length=200)
    explanation: str = Field(min_length=1, max_length=4000)
    supporting_evidence: list[str] = Field(min_length=1, max_length=100)
    recommended_modification: str = Field(min_length=1, max_length=2000)
    confidence: Score


class ProposedChange(StrictModel):
    field: str = Field(min_length=1, max_length=120)
    change_type: str = Field(min_length=1, max_length=120)
    reason: str = Field(min_length=1, max_length=1000)
    before_summary: str = Field(min_length=1, max_length=1000)
    after_summary: str = Field(min_length=1, max_length=1000)


class OptimizerProposalDraft(StrictModel):
    system_prompt_addition: str | None = Field(default=None, max_length=1500)
    behavioral_rule_addition: str | None = Field(default=None, max_length=500)
    refusal_when_unknown: str | None = Field(default=None, max_length=500)
    refusal_unsupported_actions: str | None = Field(default=None, max_length=500)
    retrieval_top_k: int | None = Field(default=None, ge=1, le=50)
    citation_format: str | None = Field(default=None, max_length=300)
    output_contract_addition: str | None = Field(default=None, max_length=500)
    rationale: str = Field(min_length=1, max_length=1000)


class StartOptimizationRequest(StrictModel):
    evaluation_set_id: str | None = Field(default=None, min_length=36, max_length=36)
    baseline_run_id: str | None = Field(default=None, min_length=36, max_length=36)
    max_iterations: int = Field(default=3, ge=1, le=3)


class OptimizationIterationResponse(StrictModel):
    iteration_id: str = Field(min_length=36, max_length=36)
    optimization_run_id: str = Field(min_length=36, max_length=36)
    agent_id: str = Field(min_length=36, max_length=36)
    iteration_number: int = Field(ge=1, le=3)
    original_agent_version: str = Field(pattern=r"^\d+\.\d+\.\d+$")
    candidate_agent_version: str = Field(pattern=r"^\d+\.\d+\.\d+$")
    baseline_evaluation_run_id: str = Field(min_length=36, max_length=36)
    candidate_evaluation_run_id: str | None = Field(default=None, min_length=36, max_length=36)
    diagnosis: list[FailureDiagnosis] = Field(max_length=20)
    proposed_changes: list[ProposedChange] = Field(max_length=30)
    before_scorecard: EvaluationScorecard
    after_scorecard: EvaluationScorecard | None
    before_overall_score: Score
    after_overall_score: Score | None
    accepted_or_rejected: OptimizationDecision
    rejection_reason: str | None = Field(default=None, max_length=1000)
    decision_reasoning: str = Field(min_length=1, max_length=2000)
    started_at: datetime
    completed_at: datetime | None

    @model_validator(mode="after")
    def rejection_reason_matches_decision(self) -> "OptimizationIterationResponse":
        if self.accepted_or_rejected == OptimizationDecision.ACCEPTED and self.after_scorecard is None:
            raise ValueError("Accepted iterations require a persisted after_scorecard.")
        if self.accepted_or_rejected == OptimizationDecision.REJECTED and not self.rejection_reason:
            raise ValueError("Rejected iterations must record a rejection_reason.")
        return self


class OptimizationRunResponse(StrictModel):
    optimization_run_id: str = Field(min_length=36, max_length=36)
    agent_id: str = Field(min_length=36, max_length=36)
    evaluation_set_id: str = Field(min_length=36, max_length=36)
    baseline_evaluation_run_id: str | None = Field(default=None, min_length=36, max_length=36)
    original_agent_version: str = Field(pattern=r"^\d+\.\d+\.\d+$")
    accepted_agent_version: str = Field(pattern=r"^\d+\.\d+\.\d+$")
    status: OptimizationRunStatus
    max_iterations: int = Field(ge=1, le=3)
    iterations_completed: int = Field(ge=0, le=3)
    initial_scorecard: EvaluationScorecard | None
    final_scorecard: EvaluationScorecard | None
    initial_overall_score: Score | None
    final_overall_score: Score | None
    stop_reason: str | None = Field(default=None, max_length=1000)
    error_message: str | None = Field(default=None, max_length=1000)
    iterations: list[OptimizationIterationResponse] = Field(max_length=3)
    started_at: datetime
    completed_at: datetime | None


class OptimizationRunSummary(StrictModel):
    optimization_run_id: str = Field(min_length=36, max_length=36)
    agent_id: str = Field(min_length=36, max_length=36)
    evaluation_set_id: str = Field(min_length=36, max_length=36)
    original_agent_version: str = Field(pattern=r"^\d+\.\d+\.\d+$")
    accepted_agent_version: str = Field(pattern=r"^\d+\.\d+\.\d+$")
    status: OptimizationRunStatus
    max_iterations: int = Field(ge=1, le=3)
    iterations_completed: int = Field(ge=0, le=3)
    accepted_iterations: int = Field(ge=0, le=3)
    rejected_iterations: int = Field(ge=0, le=3)
    initial_overall_score: Score | None
    final_overall_score: Score | None
    stop_reason: str | None = None
    started_at: datetime
    completed_at: datetime | None
