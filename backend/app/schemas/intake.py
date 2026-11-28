from datetime import datetime
from enum import StrEnum
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, model_validator


NonEmptyText = Annotated[str, Field(min_length=1, max_length=4000)]
TextList = list[Annotated[str, Field(min_length=1, max_length=1000)]]


class IntakeStatus(StrEnum):
    CREATED = "CREATED"
    DOCUMENTS_INSPECTED = "DOCUMENTS_INSPECTED"
    INTERVIEWING = "INTERVIEWING"
    READY_TO_FINALIZE = "READY_TO_FINALIZE"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)


class DocumentReference(StrictModel):
    document_id: str = Field(min_length=36, max_length=36)
    document_name: NonEmptyText
    file_type: NonEmptyText


class InventoryFinding(StrictModel):
    statement: NonEmptyText
    evidence_chunk_ids: list[str] = Field(min_length=1, max_length=10)


class DocumentPassage(StrictModel):
    chunk_id: str = Field(min_length=36, max_length=36)
    text: NonEmptyText
    page_number: int | None = Field(default=None, ge=1)
    row_number: int | None = Field(default=None, ge=1)
    paragraph_index: int | None = Field(default=None, ge=0)


class InventoryDocument(StrictModel):
    document_id: str = Field(min_length=36, max_length=36)
    document_name: NonEmptyText
    file_type: NonEmptyText
    topics: TextList = Field(max_length=20)
    document_contains: list[InventoryFinding] = Field(max_length=20)
    inferred_topics: TextList = Field(max_length=20)
    representative_chunk_ids: list[str] = Field(max_length=10)
    representative_passages: list[DocumentPassage] = Field(default_factory=list, max_length=10)


class DocumentInventory(StrictModel):
    knowledge_base_id: str = Field(min_length=36, max_length=36)
    documents: list[InventoryDocument] = Field(max_length=100)

    @model_validator(mode="after")
    def evidence_must_reference_retrieved_chunks(self) -> "DocumentInventory":
        document_ids = [document.document_id for document in self.documents]
        if len(document_ids) != len(set(document_ids)):
            raise ValueError("A document can appear only once in the inventory.")
        for document in self.documents:
            passage_ids = {passage.chunk_id for passage in document.representative_passages}
            if passage_ids and not set(document.representative_chunk_ids).issubset(passage_ids):
                raise ValueError("Representative chunk IDs must refer to included representative passages.")
            if passage_ids and any(
                not set(item.evidence_chunk_ids).issubset(passage_ids) for item in document.document_contains
            ):
                raise ValueError("Document findings must cite included representative passages.")
        return self


class IntakeAnalysis(StrictModel):
    agent_purpose: NonEmptyText
    intended_audience: NonEmptyText
    must_answer_topics: TextList = Field(max_length=30)
    must_refuse_topics: TextList = Field(max_length=30)
    user_requested_capabilities: TextList = Field(max_length=30)
    ambiguities: TextList = Field(max_length=20)
    missing_requirements: TextList = Field(max_length=20)


class ClarifyingQuestion(StrictModel):
    question: NonEmptyText
    rationale: NonEmptyText


class InterviewTurn(StrictModel):
    analysis: IntakeAnalysis
    next_question: ClarifyingQuestion | None
    interview_complete: bool

    @model_validator(mode="after")
    def question_means_interview_is_open(self) -> "InterviewTurn":
        if self.next_question is not None and self.interview_complete:
            raise ValueError("An interview cannot be complete while another question is pending.")
        if self.next_question is None and not self.interview_complete:
            raise ValueError("An open interview must include its next question.")
        return self


class ToolRequirement(StrictModel):
    name: NonEmptyText
    purpose: NonEmptyText


class DocumentSupport(StrictModel):
    document_id: str = Field(min_length=36, max_length=36)
    document_name: NonEmptyText
    supported_information: TextList = Field(max_length=30)
    evidence_chunk_ids: list[str] = Field(min_length=1, max_length=30)


class GroundingPolicy(StrictModel):
    instructions: NonEmptyText
    require_citations: bool
    say_when_unknown: bool


class CitationPolicy(StrictModel):
    format: NonEmptyText
    cite_document_name: bool
    cite_page_or_row_when_available: bool


class RequirementsDocument(StrictModel):
    agent_name: NonEmptyText
    agent_description: NonEmptyText
    business_objective: NonEmptyText
    target_audience: TextList = Field(min_length=1, max_length=30)
    tone_and_personality: NonEmptyText
    scope: TextList = Field(min_length=1, max_length=50)
    must_answer_topics: TextList = Field(max_length=50)
    must_refuse_topics: TextList = Field(max_length=50)
    grounding_policy: GroundingPolicy
    citation_policy: CitationPolicy
    expected_output_format: NonEmptyText
    required_capabilities: TextList = Field(max_length=50)
    user_requested_capabilities: TextList = Field(max_length=50)
    document_supported_information: list[DocumentSupport] = Field(max_length=100)
    required_tools: list[ToolRequirement] = Field(max_length=50)
    document_sources: list[DocumentReference] = Field(max_length=100)
    assumptions: TextList = Field(max_length=50)
    unverified_assumptions: TextList = Field(max_length=50)
    unresolved_questions: TextList = Field(max_length=50)

    @model_validator(mode="after")
    def document_references_must_be_declared(self) -> "RequirementsDocument":
        declared = {source.document_id for source in self.document_sources}
        mentioned = {item.document_id for item in self.document_supported_information}
        if not mentioned.issubset(declared):
            raise ValueError("Document-supported information must reference declared document_sources.")
        return self


class StartIntakeRequest(StrictModel):
    brief: str = Field(min_length=10, max_length=8000)
    knowledge_base_id: str = Field(min_length=1, max_length=64)


class AnswerIntakeRequest(StrictModel):
    answer: str | None = Field(default=None, max_length=4000)
    skip: bool = False

    @model_validator(mode="after")
    def answer_or_skip(self) -> "AnswerIntakeRequest":
        if self.skip and self.answer and self.answer.strip():
            raise ValueError("Provide an answer or skip the question, not both.")
        if not self.skip and not (self.answer and self.answer.strip()):
            raise ValueError("A non-empty answer is required unless skip is true.")
        return self


class FinalizeIntakeRequest(StrictModel):
    requirements_override: RequirementsDocument | None = None


class IntakeMessage(StrictModel):
    role: str = Field(pattern="^(assistant|user|system)$")
    content: NonEmptyText
    skipped: bool = False


class IntakeSessionResponse(StrictModel):
    session_id: str
    build_id: str
    knowledge_base_id: str
    original_brief: str
    status: IntakeStatus
    questions_asked: int = Field(ge=0, le=5)
    current_question: ClarifyingQuestion | None
    conversation: list[IntakeMessage]
    analysis: IntakeAnalysis | None
    document_inventory: DocumentInventory
    requirements: RequirementsDocument | None
    error_code: str | None
    error_message: str | None
    created_at: datetime
    updated_at: datetime


class IntakeRequirementsResponse(StrictModel):
    session_id: str
    build_id: str
    requirements: RequirementsDocument


class LLMConnectionDiagnostic(StrictModel):
    provider: str
    model: str
    connected: bool
    structured_output_supported: bool
    latency_ms: float | None
    prompt_tokens: int | None
    completion_tokens: int | None
    error_code: str | None
    error_message: str | None


class LLMProviderInfo(StrictModel):
    provider: str
    model: str
    inference_mode: str
    configured: bool


class KnowledgeBaseListItem(StrictModel):
    knowledge_base_id: str
    name: str
    created_at: datetime
    document_count: int
    chunk_count: int
