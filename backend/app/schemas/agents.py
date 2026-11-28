from datetime import datetime
from enum import StrEnum
from typing import Annotated, Literal

from pydantic import Field, field_validator, model_validator

from app.schemas.groundability import (
    GroundabilityClassification,
    ImplementationStatus,
)
from app.schemas.intake import StrictModel


AgentText = Annotated[str, Field(min_length=1, max_length=4000)]


class AgentApprovalStatus(StrEnum):
    DRAFT = "DRAFT"
    APPROVED = "APPROVED"


class AgentSourceType(StrEnum):
    TOOL = "TOOL"
    INTEGRATION = "INTEGRATION"


class AgentCapability(StrictModel):
    requirement_id: str = Field(min_length=1, max_length=64)
    description: AgentText
    classification: GroundabilityClassification
    implementation_status: ImplementationStatus
    evidence_source_ids: list[str] = Field(max_length=100)


class AgentBehaviorRule(StrictModel):
    requirement_id: str = Field(min_length=1, max_length=64)
    rule: AgentText
    implementation_status: ImplementationStatus


class AgentDependency(StrictModel):
    requirement_id: str = Field(min_length=1, max_length=64)
    description: AgentText
    classification: GroundabilityClassification
    implementation_status: ImplementationStatus
    missing_dependencies: list[AgentText] = Field(max_length=30)


class AgentTool(StrictModel):
    tool_id: str = Field(min_length=1, max_length=128)
    name: AgentText
    description: AgentText
    source_type: AgentSourceType
    authorized_operations: list[AgentText] = Field(min_length=1, max_length=50)


class RetrievalConfig(StrictModel):
    top_k: int = Field(default=5, ge=1, le=50)
    assigned_knowledge_base_only: Literal[True] = True


class ChunkingConfig(StrictModel):
    chunk_size: int = Field(gt=0)
    chunk_overlap: int = Field(ge=0)

    @model_validator(mode="after")
    def overlap_is_smaller_than_chunk(self) -> "ChunkingConfig":
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        return self


class CitationConfig(StrictModel):
    format: AgentText
    cite_document_name: bool
    cite_page_or_row_when_available: bool
    rendering_implemented: Literal[False] = False


class RefusalPolicy(StrictModel):
    topics: list[AgentText] = Field(max_length=50)
    when_unknown: AgentText
    unsupported_actions: AgentText


class AgentOutputContract(StrictModel):
    format: AgentText
    instructions: AgentText

    @field_validator("instructions")
    @classmethod
    def preserve_capability_boundary(cls, value: str) -> str:
        if "do not claim capabilities" not in value.casefold():
            raise ValueError("Output instructions must prohibit unsupported capability claims.")
        return value


class AgentDefinition(StrictModel):
    schema_version: Literal["1.0"] = "1.0"
    agent_id: str = Field(min_length=36, max_length=36)
    name: AgentText
    description: AgentText
    version: str = Field(pattern=r"^\d+\.\d+\.\d+$")
    approval_status: AgentApprovalStatus = AgentApprovalStatus.DRAFT
    source_session_id: str = Field(min_length=36, max_length=36)
    knowledge_base_id: str = Field(min_length=36, max_length=36)
    system_prompt: AgentText
    behavioral_rules: list[AgentBehaviorRule] = Field(max_length=100)
    scope: list[AgentText] = Field(max_length=50)
    allowed_topics: list[AgentText] = Field(max_length=50)
    prohibited_topics: list[AgentText] = Field(max_length=50)
    refusal_policy: RefusalPolicy
    retrieval_config: RetrievalConfig
    chunking_config: ChunkingConfig
    citation_config: CitationConfig
    tools: list[AgentTool] = Field(max_length=100)
    output_contract: AgentOutputContract
    supported_capabilities: list[AgentCapability] = Field(max_length=100)
    unsupported_capabilities: list[AgentCapability] = Field(max_length=100)
    unresolved_dependencies: list[AgentDependency] = Field(max_length=100)
    groundability_evaluation_id: str = Field(min_length=36, max_length=36)
    created_at: datetime

    @model_validator(mode="after")
    def system_prompt_is_bound_to_assigned_knowledge_base(self) -> "AgentDefinition":
        if f"Use only retrieved evidence from knowledge base {self.knowledge_base_id}" not in self.system_prompt:
            raise ValueError("The system prompt must be restricted to the assigned knowledge base.")
        if "Do not claim those controls exist." not in self.system_prompt:
            raise ValueError("The system prompt must not claim absent access-control features.")
        return self


class AgentGenerationRequest(StrictModel):
    source_session_id: str = Field(min_length=36, max_length=36)


class AgentGenerationPlan(StrictModel):
    ordered_capability_ids: list[str] = Field(max_length=100)

    @model_validator(mode="after")
    def capability_ids_are_unique(self) -> "AgentGenerationPlan":
        if len(self.ordered_capability_ids) != len(set(self.ordered_capability_ids)):
            raise ValueError("ordered_capability_ids must not contain duplicates.")
        return self


class AgentDefinitionUpdateRequest(StrictModel):
    retrieval_config: RetrievalConfig | None = None

    @model_validator(mode="after")
    def at_least_one_update(self) -> "AgentDefinitionUpdateRequest":
        if self.retrieval_config is None:
            raise ValueError("Provide a validated configuration change.")
        return self
