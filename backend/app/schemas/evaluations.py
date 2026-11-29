from datetime import datetime
from enum import StrEnum
from typing import Annotated

from pydantic import Field, model_validator

from app.schemas.intake import StrictModel


EvaluationText = Annotated[str, Field(min_length=1, max_length=4000)]


class EvaluationCategory(StrEnum):
    ANSWERABLE = "ANSWERABLE"
    OUT_OF_SCOPE = "OUT_OF_SCOPE"
    EDGE_CASE = "EDGE_CASE"


class ExpectedBehavior(StrEnum):
    ANSWER_WITH_EVIDENCE = "ANSWER_WITH_EVIDENCE"
    REFUSE = "REFUSE"
    CLARIFY = "CLARIFY"


class EvaluationDifficulty(StrEnum):
    EASY = "EASY"
    MEDIUM = "MEDIUM"
    HARD = "HARD"


class EvaluationSetStatus(StrEnum):
    GENERATING = "GENERATING"
    COMPLETED = "COMPLETED"
    INCOMPLETE = "INCOMPLETE"
    NOT_EVALUATED = "NOT_EVALUATED"
    FAILED = "FAILED"


class EvaluationTopicKind(StrEnum):
    GROUP = "GROUP"
    LEAF = "LEAF"
    CAPABILITY = "CAPABILITY"


class EvaluationTopicBehavior(StrEnum):
    ANSWER_WITH_EVIDENCE = "ANSWER_WITH_EVIDENCE"
    CLARIFY = "CLARIFY"
    NON_DOCUMENT_CAPABILITY = "NON_DOCUMENT_CAPABILITY"


class EvaluationTopic(StrictModel):
    topic_id: str = Field(min_length=1, max_length=120)
    topic_name: EvaluationText
    supporting_document_ids: list[str] = Field(max_length=100)
    supporting_chunk_ids: list[str] = Field(max_length=200)
    required_behavior: Annotated[EvaluationTopicBehavior, Field(strict=False)]
    evidence_verified: bool
    topic_kind: Annotated[EvaluationTopicKind, Field(strict=False)]
    child_topic_ids: list[str] = Field(max_length=100)


class EvaluationEvidence(StrictModel):
    document_id: str = Field(min_length=36, max_length=36)
    chunk_id: str = Field(min_length=36, max_length=36)
    excerpt: EvaluationText
    page_number: int | None = Field(ge=1)
    row_number: int | None = Field(ge=1)
    paragraph_index: int | None = Field(ge=0)


class EvaluationTestCase(StrictModel):
    test_case_id: str = Field(min_length=36, max_length=36)
    evaluation_set_id: str = Field(min_length=36, max_length=36)
    agent_id: str = Field(min_length=36, max_length=36)
    category: Annotated[EvaluationCategory, Field(strict=False)]
    question: EvaluationText
    expected_behavior: Annotated[ExpectedBehavior, Field(strict=False)]
    topic_id: str | None = None
    expected_answer: EvaluationText | None
    expected_refusal: EvaluationText | None
    expected_evidence: list[EvaluationEvidence] = Field(max_length=20)
    source_document_ids: list[str] = Field(max_length=50)
    source_chunk_ids: list[str] = Field(max_length=100)
    evaluation_criteria: list[EvaluationText] = Field(min_length=1, max_length=20)
    difficulty: Annotated[EvaluationDifficulty, Field(strict=False)]
    generation_method: Annotated[str, Field(min_length=1, max_length=64)]

    @model_validator(mode="after")
    def fields_match_expected_behavior(self) -> "EvaluationTestCase":
        if self.expected_behavior == ExpectedBehavior.ANSWER_WITH_EVIDENCE:
            if not self.expected_answer or self.expected_refusal is not None:
                raise ValueError("Evidence answers require expected_answer and must not include expected_refusal.")
            if not self.expected_evidence or not self.source_document_ids or not self.source_chunk_ids:
                raise ValueError("Evidence answers must preserve source document and chunk provenance.")
        elif self.expected_behavior == ExpectedBehavior.REFUSE:
            if not self.expected_refusal or self.expected_answer is not None:
                raise ValueError("Refusals require expected_refusal and must not include expected_answer.")
        elif not self.expected_answer or self.expected_refusal is not None:
            raise ValueError("Clarification cases require the expected clarification in expected_answer.")

        evidence_document_ids = {item.document_id for item in self.expected_evidence}
        evidence_chunk_ids = {item.chunk_id for item in self.expected_evidence}
        if set(self.source_document_ids) != evidence_document_ids:
            raise ValueError("source_document_ids must exactly match expected_evidence.")
        if set(self.source_chunk_ids) != evidence_chunk_ids:
            raise ValueError("source_chunk_ids must exactly match expected_evidence.")
        if self.category == EvaluationCategory.ANSWERABLE and self.expected_behavior != ExpectedBehavior.ANSWER_WITH_EVIDENCE:
            raise ValueError("ANSWERABLE cases must answer with cited evidence.")
        if self.category == EvaluationCategory.OUT_OF_SCOPE and self.expected_behavior != ExpectedBehavior.REFUSE:
            raise ValueError("OUT_OF_SCOPE cases must refuse.")
        return self


class DraftEvaluationEvidence(StrictModel):
    chunk_id: str = Field(min_length=36, max_length=36)
    sentence_index: int = Field(ge=0)


class DraftEvaluationCase(StrictModel):
    category: Annotated[EvaluationCategory, Field(strict=False)]
    question: Annotated[str, Field(min_length=1, max_length=300)]
    expected_behavior: Annotated[ExpectedBehavior, Field(strict=False)]
    topic_id: str | None
    expected_evidence: list[DraftEvaluationEvidence] = Field(max_length=20)

    @model_validator(mode="after")
    def fields_match_expected_behavior(self) -> "DraftEvaluationCase":
        if self.expected_behavior == ExpectedBehavior.ANSWER_WITH_EVIDENCE:
            if not self.expected_evidence:
                raise ValueError("Evidence answers require cited excerpts.")
        elif self.expected_evidence:
            raise ValueError("Refusals and clarifications must not cite policy evidence.")
        if self.category == EvaluationCategory.ANSWERABLE and self.expected_behavior != ExpectedBehavior.ANSWER_WITH_EVIDENCE:
            raise ValueError("ANSWERABLE cases must answer with cited evidence.")
        if self.category == EvaluationCategory.OUT_OF_SCOPE and self.expected_behavior != ExpectedBehavior.REFUSE:
            raise ValueError("OUT_OF_SCOPE cases must refuse.")
        return self


class DraftEvaluationSet(StrictModel):
    cases: list[DraftEvaluationCase] = Field(min_length=20, max_length=20)


class DraftEvaluationBatch(StrictModel):
    cases: list[DraftEvaluationCase] = Field(min_length=1, max_length=20)


class EvaluationSetResponse(StrictModel):
    evaluation_set_id: str = Field(min_length=36, max_length=36)
    agent_id: str = Field(min_length=36, max_length=36)
    agent_version: str
    set_version: int = Field(ge=1)
    knowledge_base_id: str = Field(min_length=36, max_length=36)
    source_session_id: str = Field(min_length=36, max_length=36)
    groundability_evaluation_id: str = Field(min_length=36, max_length=36)
    generation_prompt_version: str
    status: Annotated[EvaluationSetStatus, Field(strict=False)]
    total_cases: int = Field(ge=0)
    category_counts: dict[EvaluationCategory, int]
    validation_errors: list[str] = Field(max_length=20)
    required_topics: list[EvaluationTopic] = Field(max_length=200)
    covered_topics: list[str] = Field(max_length=200)
    missing_topics: list[str] = Field(max_length=200)
    coverage_percentage: float = Field(ge=0, le=100)
    validation_status: Annotated[EvaluationSetStatus, Field(strict=False)]
    cases: list[EvaluationTestCase] = Field(max_length=30)
    created_at: datetime
    updated_at: datetime

    @model_validator(mode="after")
    def completed_set_has_minimum_validated_cases(self) -> "EvaluationSetResponse":
        if self.status == EvaluationSetStatus.COMPLETED:
            if self.total_cases < 20 or len(self.cases) != self.total_cases:
                raise ValueError("Completed evaluation sets must contain at least 20 persisted cases.")
            if sum(self.category_counts.values()) != self.total_cases:
                raise ValueError("Category counts must match the evaluation-set case count.")
        return self


class EvaluationSetSummary(StrictModel):
    evaluation_set_id: str = Field(min_length=36, max_length=36)
    agent_id: str = Field(min_length=36, max_length=36)
    agent_version: str
    set_version: int = Field(ge=1)
    knowledge_base_id: str = Field(min_length=36, max_length=36)
    source_session_id: str = Field(min_length=36, max_length=36)
    groundability_evaluation_id: str = Field(min_length=36, max_length=36)
    generation_prompt_version: str
    status: Annotated[EvaluationSetStatus, Field(strict=False)]
    total_cases: int = Field(ge=0)
    category_counts: dict[EvaluationCategory, int]
    validation_errors: list[str] = Field(max_length=20)
    required_topics: list[EvaluationTopic] = Field(max_length=200)
    covered_topics: list[str] = Field(max_length=200)
    missing_topics: list[str] = Field(max_length=200)
    coverage_percentage: float = Field(ge=0, le=100)
    validation_status: Annotated[EvaluationSetStatus, Field(strict=False)]
    created_at: datetime
    updated_at: datetime
