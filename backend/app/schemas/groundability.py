from datetime import datetime
from enum import StrEnum
from typing import Annotated

from pydantic import Field, model_validator

from app.schemas.intake import StrictModel


GroundabilityText = Annotated[str, Field(min_length=1, max_length=4000)]


class GroundabilityClassification(StrEnum):
    DOCUMENT_SUPPORTED = "DOCUMENT_SUPPORTED"
    TOOL_SUPPORTED = "TOOL_SUPPORTED"
    DOCUMENT_AND_TOOL_SUPPORTED = "DOCUMENT_AND_TOOL_SUPPORTED"
    IMPLEMENTABLE = "IMPLEMENTABLE"
    NOT_IMPLEMENTED = "NOT_IMPLEMENTED"
    UNSUPPORTED = "UNSUPPORTED"
    UNCONFIGURED_DEPENDENCY = "UNCONFIGURED_DEPENDENCY"
    NEEDS_CLARIFICATION = "NEEDS_CLARIFICATION"


class RequirementType(StrEnum):
    KNOWLEDGE = "KNOWLEDGE"
    BEHAVIOR = "BEHAVIOR"
    RUNTIME_CAPABILITY = "RUNTIME_CAPABILITY"
    TOOL_CAPABILITY = "TOOL_CAPABILITY"
    EXTERNAL_INTEGRATION = "EXTERNAL_INTEGRATION"
    CLARIFICATION = "CLARIFICATION"


class ImplementationStatus(StrEnum):
    ALREADY_IMPLEMENTED = "ALREADY_IMPLEMENTED"
    IMPLEMENTABLE = "IMPLEMENTABLE"
    NOT_IMPLEMENTED = "NOT_IMPLEMENTED"
    UNCONFIGURED = "UNCONFIGURED"
    NEEDS_CLARIFICATION = "NEEDS_CLARIFICATION"
    UNVERIFIED = "UNVERIFIED"


class EvidenceType(StrEnum):
    DOCUMENT = "DOCUMENT"
    RUNTIME_PROVENANCE = "RUNTIME_PROVENANCE"
    POLICY_INSTRUCTION = "POLICY_INSTRUCTION"
    TOOL_REGISTRY = "TOOL_REGISTRY"
    INTEGRATION_REGISTRY = "INTEGRATION_REGISTRY"
    NONE = "NONE"


class GroundabilityStatus(StrEnum):
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    STALE = "STALE"


class GroundabilityEvidenceSource(StrictModel):
    source_type: str = Field(pattern="^(document|tool|integration|runtime)$")
    source_id: str = Field(min_length=1, max_length=128)
    source_name: GroundabilityText
    chunk_id: str | None = Field(default=None, min_length=36, max_length=36)
    page_number: int | None = Field(default=None, ge=1)
    row_number: int | None = Field(default=None, ge=1)
    paragraph_index: int | None = Field(default=None, ge=0)
    excerpt: str | None = Field(default=None, max_length=2000)


class GroundabilityCapabilityDetail(StrictModel):
    capability: GroundabilityText
    implementation_status: ImplementationStatus
    explanation: GroundabilityText


class GroundabilityRequirementResult(StrictModel):
    requirement_id: str = Field(min_length=1, max_length=64)
    requirement_description: GroundabilityText
    source_fields: list[str] = Field(min_length=1, max_length=50)
    classification: GroundabilityClassification
    requirement_type: RequirementType = RequirementType.KNOWLEDGE
    implementation_status: ImplementationStatus = ImplementationStatus.UNVERIFIED
    evidence_type: EvidenceType = EvidenceType.NONE
    classification_reason: GroundabilityText = "No classification reason was recorded."
    evidence_sources: list[GroundabilityEvidenceSource] = Field(max_length=100)
    capability_details: list[GroundabilityCapabilityDetail] = Field(default_factory=list, max_length=10)
    supporting_tool_ids: list[str] = Field(max_length=50)
    missing_dependencies: list[GroundabilityText] = Field(max_length=30)
    explanation: GroundabilityText
    recommended_action: GroundabilityText
    confidence: float = Field(ge=0, le=1)


class GroundabilitySummary(StrictModel):
    total_requirements: int = Field(ge=0)
    supported_requirements: int = Field(ge=0)
    unsupported_requirements: int = Field(ge=0)
    unconfigured_dependencies: int = Field(ge=0)
    needs_clarification: int = Field(ge=0)
    implementable_requirements: int = Field(default=0, ge=0)
    not_implemented_requirements: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def totals_match(self) -> "GroundabilitySummary":
        if self.total_requirements != (
            self.supported_requirements
            + self.unsupported_requirements
            + self.unconfigured_dependencies
            + self.needs_clarification
            + self.implementable_requirements
            + self.not_implemented_requirements
        ):
            raise ValueError("Groundability summary categories must add up to the total.")
        return self


class GroundabilityEvaluationResponse(StrictModel):
    evaluation_id: str
    session_id: str
    build_id: str
    knowledge_base_id: str
    status: GroundabilityStatus
    summary: GroundabilitySummary
    requirements: list[GroundabilityRequirementResult]
    error_code: str | None
    error_message: str | None
    created_at: datetime
    updated_at: datetime
