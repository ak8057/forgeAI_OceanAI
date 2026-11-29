from datetime import datetime
from enum import StrEnum
from typing import Any

from pydantic import Field

from app.schemas.agents import (
    AgentApprovalStatus,
    AgentBehaviorRule,
    AgentCapability,
    AgentDependency,
    AgentOutputContract,
    AgentTool,
    ChunkingConfig,
    CitationConfig,
    RefusalPolicy,
    RetrievalConfig,
)
from app.schemas.intake import StrictModel


class RuntimeExecutionStatus(StrEnum):
    COMPLETED = "COMPLETED"
    REFUSED = "REFUSED"
    PROVIDER_ERROR = "PROVIDER_ERROR"


class RuntimeCitation(StrictModel):
    document_id: str = Field(min_length=36, max_length=36)
    document_name: str = Field(min_length=1, max_length=255)
    chunk_id: str = Field(min_length=36, max_length=36)
    page_number: int | None = Field(default=None, ge=1)
    row_number: int | None = Field(default=None, ge=1)
    paragraph_index: int | None = Field(default=None, ge=0)
    excerpt: str = Field(min_length=1, max_length=2000)


class RuntimeEvidence(StrictModel):
    document_id: str = Field(min_length=36, max_length=36)
    document_name: str = Field(min_length=1, max_length=255)
    chunk_id: str = Field(min_length=36, max_length=36)
    page_number: int | None = Field(default=None, ge=1)
    row_number: int | None = Field(default=None, ge=1)
    paragraph_index: int | None = Field(default=None, ge=0)
    distance: float
    text: str = Field(min_length=1, max_length=8000)


class RuntimeToolInvocation(StrictModel):
    tool_id: str = Field(min_length=1, max_length=128)
    operation: str = Field(min_length=1, max_length=128)
    arguments: dict[str, Any] = Field(default_factory=dict)


class RuntimeToolExecution(StrictModel):
    tool_id: str = Field(min_length=1, max_length=128)
    name: str = Field(min_length=1, max_length=255)
    operation: str = Field(min_length=1, max_length=128)
    authorized: bool
    executed: bool
    output_summary: str = Field(min_length=1, max_length=2000)


class RuntimeQueryRequest(StrictModel):
    query: str = Field(min_length=1, max_length=4000)
    agent_version: str | None = Field(default=None, pattern=r"^\d+\.\d+\.\d+$")
    tool_requests: list[RuntimeToolInvocation] = Field(default_factory=list, max_length=10)


class RuntimeQueryResponse(StrictModel):
    execution_id: str = Field(min_length=36, max_length=36)
    agent_id: str = Field(min_length=36, max_length=36)
    agent_version: str = Field(pattern=r"^\d+\.\d+\.\d+$")
    knowledge_base_id: str = Field(min_length=36, max_length=36)
    query: str = Field(min_length=1, max_length=4000)
    status: RuntimeExecutionStatus
    refused: bool
    refusal_reason: str | None = None
    answer: str
    citations: list[RuntimeCitation] = Field(default_factory=list)
    evidence: list[RuntimeEvidence] = Field(default_factory=list)
    tool_executions: list[RuntimeToolExecution] = Field(default_factory=list)
    contract_valid: bool
    contract_violations: list[str] = Field(default_factory=list)
    unavailable_capabilities: list[str] = Field(default_factory=list)
    error_code: str | None = None
    error_message: str | None = None
    created_at: datetime


class RuntimeMetadataResponse(StrictModel):
    agent_id: str = Field(min_length=36, max_length=36)
    name: str
    description: str
    version: str = Field(pattern=r"^\d+\.\d+\.\d+$")
    approval_status: AgentApprovalStatus
    knowledge_base_id: str = Field(min_length=36, max_length=36)
    scope: list[str]
    allowed_topics: list[str]
    prohibited_topics: list[str]
    retrieval_config: RetrievalConfig
    chunking_config: ChunkingConfig
    citation_config: CitationConfig
    tools: list[AgentTool]
    output_contract: AgentOutputContract
    supported_capabilities: list[AgentCapability]
    unsupported_capabilities: list[AgentCapability]
    unresolved_dependencies: list[AgentDependency]
    behavioral_rules: list[AgentBehaviorRule]
    refusal_policy: RefusalPolicy
    runtime_ready: bool
    unavailable_reason: str | None = None
