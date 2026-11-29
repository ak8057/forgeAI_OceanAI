from datetime import datetime, timezone

from sqlalchemy import Boolean, DateTime, ForeignKey, Index, Integer, String, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.core.database import Base


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class KnowledgeBase(Base):
    __tablename__ = "knowledge_bases"

    knowledge_base_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)
    documents: Mapped[list["DocumentRecord"]] = relationship(
        back_populates="knowledge_base",
        cascade="all, delete-orphan",
    )


class DocumentRecord(Base):
    __tablename__ = "documents"
    __table_args__ = (
        UniqueConstraint("knowledge_base_id", "file_hash", name="uq_documents_kb_hash"),
        Index("ix_documents_knowledge_base_id", "knowledge_base_id"),
    )

    document_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    knowledge_base_id: Mapped[str] = mapped_column(
        ForeignKey("knowledge_bases.knowledge_base_id", ondelete="CASCADE"),
        nullable=False,
    )
    document_name: Mapped[str] = mapped_column(String(255), nullable=False)
    file_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    file_type: Mapped[str] = mapped_column(String(16), nullable=False)
    processing_status: Mapped[str] = mapped_column(String(20), nullable=False)
    chunk_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    error_code: Mapped[str | None] = mapped_column(String(64), nullable=True)
    error_message: Mapped[str | None] = mapped_column(String(500), nullable=True)
    storage_key: Mapped[str | None] = mapped_column(String(255), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, onupdate=utc_now, nullable=False)
    knowledge_base: Mapped[KnowledgeBase] = relationship(back_populates="documents")


class IntakeSession(Base):
    __tablename__ = "intake_sessions"

    session_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    build_id: Mapped[str] = mapped_column(String(36), unique=True, nullable=False)
    knowledge_base_id: Mapped[str] = mapped_column(
        ForeignKey("knowledge_bases.knowledge_base_id"),
        nullable=False,
        index=True,
    )
    original_brief: Mapped[str] = mapped_column(String(8000), nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False)
    questions_asked: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    current_question_json: Mapped[str | None] = mapped_column(nullable=True)
    conversation_json: Mapped[str] = mapped_column(nullable=False, default="[]")
    document_inventory_json: Mapped[str] = mapped_column(nullable=False, default="{}")
    initial_analysis_json: Mapped[str] = mapped_column(nullable=False, default="{}")
    requirements_json: Mapped[str | None] = mapped_column(nullable=True)
    artifact_path: Mapped[str | None] = mapped_column(String(255), nullable=True)
    error_code: Mapped[str | None] = mapped_column(String(64), nullable=True)
    error_message: Mapped[str | None] = mapped_column(String(500), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, onupdate=utc_now, nullable=False)


class GroundabilityEvaluation(Base):
    __tablename__ = "groundability_evaluations"

    evaluation_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    session_id: Mapped[str] = mapped_column(
        ForeignKey("intake_sessions.session_id", ondelete="CASCADE"),
        nullable=False,
        unique=True,
        index=True,
    )
    build_id: Mapped[str] = mapped_column(String(36), nullable=False, index=True)
    knowledge_base_id: Mapped[str] = mapped_column(String(36), nullable=False)
    status: Mapped[str] = mapped_column(String(24), nullable=False)
    requirements_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    result_json: Mapped[str] = mapped_column(nullable=False)
    error_code: Mapped[str | None] = mapped_column(String(64), nullable=True)
    error_message: Mapped[str | None] = mapped_column(String(500), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, onupdate=utc_now, nullable=False)


class AgentDefinitionRecord(Base):
    __tablename__ = "agent_definition_records"
    __table_args__ = (
        UniqueConstraint("agent_id", "version", name="uq_agent_definition_version"),
        Index("ix_agent_definition_source_session", "source_session_id"),
    )

    record_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    agent_id: Mapped[str] = mapped_column(String(36), nullable=False, index=True)
    version: Mapped[str] = mapped_column(String(32), nullable=False)
    source_session_id: Mapped[str] = mapped_column(
        ForeignKey("intake_sessions.session_id", ondelete="CASCADE"),
        nullable=False,
    )
    knowledge_base_id: Mapped[str] = mapped_column(
        ForeignKey("knowledge_bases.knowledge_base_id", ondelete="CASCADE"),
        nullable=False,
    )
    groundability_evaluation_id: Mapped[str] = mapped_column(
        ForeignKey("groundability_evaluations.evaluation_id", ondelete="CASCADE"),
        nullable=False,
    )
    definition_json: Mapped[str] = mapped_column(nullable=False)
    is_accepted: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)


class EvaluationSetRecord(Base):
    __tablename__ = "evaluation_sets"
    __table_args__ = (
        UniqueConstraint("agent_id", "set_version", name="uq_evaluation_set_agent_version"),
        Index("ix_evaluation_set_agent_id", "agent_id"),
    )

    evaluation_set_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    agent_id: Mapped[str] = mapped_column(String(36), nullable=False)
    agent_version: Mapped[str] = mapped_column(String(32), nullable=False)
    set_version: Mapped[int] = mapped_column(Integer, nullable=False)
    knowledge_base_id: Mapped[str] = mapped_column(
        ForeignKey("knowledge_bases.knowledge_base_id", ondelete="CASCADE"),
        nullable=False,
    )
    source_session_id: Mapped[str] = mapped_column(
        ForeignKey("intake_sessions.session_id", ondelete="CASCADE"),
        nullable=False,
    )
    groundability_evaluation_id: Mapped[str] = mapped_column(
        ForeignKey("groundability_evaluations.evaluation_id", ondelete="CASCADE"),
        nullable=False,
    )
    generation_prompt_version: Mapped[str] = mapped_column(String(32), nullable=False)
    status: Mapped[str] = mapped_column(String(24), nullable=False)
    total_cases: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    category_counts_json: Mapped[str] = mapped_column(nullable=False, default="{}")
    validation_errors_json: Mapped[str] = mapped_column(nullable=False, default="[]")
    required_topics_json: Mapped[str] = mapped_column(nullable=False, default="[]")
    covered_topics_json: Mapped[str] = mapped_column(nullable=False, default="[]")
    missing_topics_json: Mapped[str] = mapped_column(nullable=False, default="[]")
    coverage_percentage: Mapped[float] = mapped_column(default=0, nullable=False)
    validation_status: Mapped[str] = mapped_column(String(24), nullable=False, default="NOT_EVALUATED")
    error_code: Mapped[str | None] = mapped_column(String(64), nullable=True)
    error_message: Mapped[str | None] = mapped_column(String(500), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, onupdate=utc_now, nullable=False)


class EvaluationTestCaseRecord(Base):
    __tablename__ = "evaluation_test_cases"
    __table_args__ = (
        UniqueConstraint("evaluation_set_id", "ordinal", name="uq_evaluation_test_case_ordinal"),
        Index("ix_evaluation_test_case_set_id", "evaluation_set_id"),
    )

    test_case_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    evaluation_set_id: Mapped[str] = mapped_column(
        ForeignKey("evaluation_sets.evaluation_set_id", ondelete="CASCADE"),
        nullable=False,
    )
    ordinal: Mapped[int] = mapped_column(Integer, nullable=False)
    test_case_json: Mapped[str] = mapped_column(nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)


class EvaluationRunRecord(Base):
    __tablename__ = "evaluation_runs"
    __table_args__ = (
        Index("ix_evaluation_run_agent_id", "agent_id"),
        Index("ix_evaluation_run_evaluation_set_id", "evaluation_set_id"),
    )

    evaluation_run_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    evaluation_set_id: Mapped[str] = mapped_column(
        ForeignKey("evaluation_sets.evaluation_set_id", ondelete="CASCADE"),
        nullable=False,
    )
    agent_id: Mapped[str] = mapped_column(String(36), nullable=False)
    agent_version: Mapped[str] = mapped_column(String(32), nullable=False)
    knowledge_base_id: Mapped[str] = mapped_column(
        ForeignKey("knowledge_bases.knowledge_base_id", ondelete="CASCADE"),
        nullable=False,
    )
    set_version: Mapped[int] = mapped_column(Integer, nullable=False)
    generation_prompt_version: Mapped[str] = mapped_column(String(32), nullable=False)
    status: Mapped[str] = mapped_column(String(24), nullable=False)
    scoring_method: Mapped[str] = mapped_column(String(120), nullable=False)
    total_cases: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    passed_cases: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    failed_cases: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    scorecard_json: Mapped[str | None] = mapped_column(nullable=True)
    error_message: Mapped[str | None] = mapped_column(String(1000), nullable=True)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class EvaluationCaseResultRecord(Base):
    __tablename__ = "evaluation_case_results"
    __table_args__ = (
        UniqueConstraint("evaluation_run_id", "test_case_id", name="uq_evaluation_run_test_case"),
        Index("ix_evaluation_case_result_run_id", "evaluation_run_id"),
    )

    result_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    evaluation_run_id: Mapped[str] = mapped_column(
        ForeignKey("evaluation_runs.evaluation_run_id", ondelete="CASCADE"),
        nullable=False,
    )
    test_case_id: Mapped[str] = mapped_column(String(36), nullable=False)
    ordinal: Mapped[int] = mapped_column(Integer, nullable=False)
    result_json: Mapped[str] = mapped_column(nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)


class OptimizationRunRecord(Base):
    __tablename__ = "optimization_runs"
    __table_args__ = (
        Index("ix_optimization_run_agent_id", "agent_id"),
        Index("ix_optimization_run_evaluation_set_id", "evaluation_set_id"),
    )

    optimization_run_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    agent_id: Mapped[str] = mapped_column(String(36), nullable=False)
    evaluation_set_id: Mapped[str] = mapped_column(
        ForeignKey("evaluation_sets.evaluation_set_id", ondelete="CASCADE"),
        nullable=False,
    )
    baseline_evaluation_run_id: Mapped[str | None] = mapped_column(
        ForeignKey("evaluation_runs.evaluation_run_id", ondelete="SET NULL"),
        nullable=True,
    )
    original_agent_version: Mapped[str] = mapped_column(String(32), nullable=False)
    accepted_agent_version: Mapped[str] = mapped_column(String(32), nullable=False)
    status: Mapped[str] = mapped_column(String(24), nullable=False)
    max_iterations: Mapped[int] = mapped_column(Integer, default=3, nullable=False)
    iterations_completed: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    initial_scorecard_json: Mapped[str | None] = mapped_column(nullable=True)
    final_scorecard_json: Mapped[str | None] = mapped_column(nullable=True)
    stop_reason: Mapped[str | None] = mapped_column(String(1000), nullable=True)
    error_message: Mapped[str | None] = mapped_column(String(1000), nullable=True)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class OptimizationIterationRecord(Base):
    __tablename__ = "optimization_iterations"
    __table_args__ = (
        UniqueConstraint("optimization_run_id", "iteration_number", name="uq_optimization_iteration_number"),
        Index("ix_optimization_iteration_run_id", "optimization_run_id"),
    )

    iteration_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    optimization_run_id: Mapped[str] = mapped_column(
        ForeignKey("optimization_runs.optimization_run_id", ondelete="CASCADE"),
        nullable=False,
    )
    agent_id: Mapped[str] = mapped_column(String(36), nullable=False)
    iteration_number: Mapped[int] = mapped_column(Integer, nullable=False)
    original_agent_version: Mapped[str] = mapped_column(String(32), nullable=False)
    candidate_agent_version: Mapped[str] = mapped_column(String(32), nullable=False)
    baseline_evaluation_run_id: Mapped[str] = mapped_column(String(36), nullable=False)
    candidate_evaluation_run_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    diagnosis_json: Mapped[str] = mapped_column(nullable=False)
    proposed_changes_json: Mapped[str] = mapped_column(nullable=False)
    before_scorecard_json: Mapped[str] = mapped_column(nullable=False)
    after_scorecard_json: Mapped[str | None] = mapped_column(nullable=True)
    decision: Mapped[str] = mapped_column(String(16), nullable=False)
    rejection_reason: Mapped[str | None] = mapped_column(String(1000), nullable=True)
    decision_reasoning: Mapped[str] = mapped_column(String(2000), nullable=False)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class AgentExecutionRecord(Base):
    __tablename__ = "agent_executions"
    __table_args__ = (
        Index("ix_agent_execution_agent_id", "agent_id"),
    )

    execution_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    agent_id: Mapped[str] = mapped_column(String(36), nullable=False)
    agent_version: Mapped[str] = mapped_column(String(32), nullable=False)
    knowledge_base_id: Mapped[str] = mapped_column(String(36), nullable=False)
    query: Mapped[str] = mapped_column(String(4000), nullable=False)
    status: Mapped[str] = mapped_column(String(24), nullable=False)
    refused: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    refusal_reason: Mapped[str | None] = mapped_column(String(1000), nullable=True)
    answer: Mapped[str] = mapped_column(nullable=False, default="")
    citations_json: Mapped[str] = mapped_column(nullable=False, default="[]")
    evidence_json: Mapped[str] = mapped_column(nullable=False, default="[]")
    tool_executions_json: Mapped[str] = mapped_column(nullable=False, default="[]")
    contract_valid: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    contract_violations_json: Mapped[str] = mapped_column(nullable=False, default="[]")
    unavailable_capabilities_json: Mapped[str] = mapped_column(nullable=False, default="[]")
    error_code: Mapped[str | None] = mapped_column(String(64), nullable=True)
    error_message: Mapped[str | None] = mapped_column(String(1000), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)
