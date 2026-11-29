import json
import logging
from collections import defaultdict
from uuid import UUID, uuid4

from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.models.documents import (
    AgentDefinitionRecord,
    EvaluationCaseResultRecord,
    EvaluationRunRecord,
    EvaluationSetRecord,
    OptimizationIterationRecord,
    OptimizationRunRecord,
    utc_now,
)
from app.schemas.agents import (
    AgentBehaviorRule,
    AgentDefinition,
    CitationConfig,
    RefusalPolicy,
    RetrievalConfig,
)
from app.schemas.evaluations import ExpectedBehavior
from app.schemas.groundability import ImplementationStatus
from app.schemas.judge import (
    EvaluationCaseResult,
    EvaluationRunResponse,
    EvaluationRunStatus,
    EvaluationScorecard,
    FailureCategory,
)
from app.schemas.optimization import (
    CriticFailureCategory,
    FailureDiagnosis,
    OptimizationDecision,
    OptimizationIterationResponse,
    OptimizationRunResponse,
    OptimizationRunStatus,
    OptimizationRunSummary,
    OptimizerProposalDraft,
    ProposedChange,
    StartOptimizationRequest,
)
from app.services.evaluation_judge import EvaluationJudgeService, EvaluationRunError
from app.services.llm_errors import LLMError
from app.services.llm_provider import LLMProvider

logger = logging.getLogger(__name__)

MAX_OPTIMIZATION_ITERATIONS = 3
MAX_AGENT_SYSTEM_PROMPT_CHARS = 4000
MAX_RETRIEVAL_TOP_K = 50
MIN_OVERALL_IMPROVEMENT = 0.0001
MAX_CORRECTNESS_TOLERANCE = 0.05

TOOL_FAILURE_MARKERS = (
    "tool failed",
    "tool error",
    "tool execution",
    "cannot execute tool",
    "unauthorized operation",
    "integration failed",
    "external action",
)

WEAKENING_PHRASES = (
    "guess when unknown",
    "you may invent",
    "fabricate facts",
    "ignore the knowledge base",
    "use external knowledge",
    "skip citations",
    "do not refuse",
    "always answer even if unknown",
)

OPTIMIZER_PROPOSAL_SYSTEM = (
    "You are an agent configuration optimizer. Given diagnosed evaluation failures and the current "
    "agent definition, propose minimal, targeted refinements ONLY to allowed fields "
    "(system_prompt_addition, behavioral_rule_addition, refusal_when_unknown, refusal_unsupported_actions, "
    "retrieval_top_k, citation_format, output_contract_addition). Never invent tools or integrations, "
    "never change knowledge_base_id, never weaken refusal or grounding safeguards, and return only the "
    "required structured JSON."
)


class OptimizationError(Exception):
    def __init__(
        self,
        code: str,
        message: str,
        status_code: int = 400,
        optimization_run_id: str | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.status_code = status_code
        self.optimization_run_id = optimization_run_id


def scorecard_overall_score(scorecard: EvaluationScorecard) -> float:
    """Compute the fixed weighted overall score from a persisted scorecard."""
    return round(
        0.35 * scorecard.average_correctness
        + 0.30 * scorecard.average_groundedness
        + 0.20 * scorecard.average_refusal
        + 0.15 * scorecard.average_citation,
        4,
    )


class CriticAnalyzer:
    """Diagnoses failed evaluation cases into actionable root-cause categories."""

    _CONFIDENCE = {
        CriticFailureCategory.PROVIDER_FAILURE: 0.99,
        CriticFailureCategory.CITATION_FAILURE: 0.95,
        CriticFailureCategory.RETRIEVAL_MISS: 0.92,
        CriticFailureCategory.WRONG_REFUSAL: 0.92,
        CriticFailureCategory.HALLUCINATION: 0.90,
        CriticFailureCategory.TOOL_FAILURE: 0.88,
        CriticFailureCategory.PROMPT_DEFECT: 0.85,
        CriticFailureCategory.OTHER: 0.75,
    }

    @staticmethod
    def classify_case(
        definition: AgentDefinition,
        case: EvaluationCaseResult,
    ) -> CriticFailureCategory:
        """Map an evaluation case failure to a Critic root-cause category."""
        if case.failure_category == FailureCategory.MODEL_ERROR:
            return CriticFailureCategory.PROVIDER_FAILURE
        if case.failure_category == FailureCategory.MISSING_EVIDENCE:
            return CriticFailureCategory.RETRIEVAL_MISS
        if case.failure_category == FailureCategory.INVALID_CITATION:
            return CriticFailureCategory.CITATION_FAILURE
        if case.failure_category == FailureCategory.REFUSAL_MISMATCH:
            return CriticFailureCategory.WRONG_REFUSAL
        if case.failure_category == FailureCategory.UNSUPPORTED_CLAIM:
            if (
                case.expected_behavior == ExpectedBehavior.ANSWER_WITH_EVIDENCE
                and case.missing_evidence_ids
                and case.correctness_score >= 0.6
            ):
                return CriticFailureCategory.RETRIEVAL_MISS
            return CriticFailureCategory.HALLUCINATION

        lowered_answer = case.actual_answer.casefold()
        lowered_explanation = case.explanation.casefold()
        if any(
            marker in lowered_answer or marker in lowered_explanation
            for marker in TOOL_FAILURE_MARKERS
        ) or (
            definition.tools
            and case.failure_category == FailureCategory.ANSWER_MISMATCH
            and any(tool.name.casefold() in case.question.casefold() for tool in definition.tools)
        ):
            return CriticFailureCategory.TOOL_FAILURE

        if case.failure_category in {
            FailureCategory.ANSWER_MISMATCH,
            FailureCategory.CLARIFICATION_MISMATCH,
        }:
            return CriticFailureCategory.PROMPT_DEFECT
        return CriticFailureCategory.OTHER

    @classmethod
    def diagnose(
        cls,
        definition: AgentDefinition,
        cases: list[EvaluationCaseResult],
    ) -> list[FailureDiagnosis]:
        """Group failed cases by diagnosis category with evidence and recommendations."""
        grouped: dict[CriticFailureCategory, list[EvaluationCaseResult]] = defaultdict(list)
        for case in cases:
            if not case.passed or case.failure_category is not None:
                grouped[cls.classify_case(definition, case)].append(case)

        diagnoses: list[FailureDiagnosis] = []
        for category in CriticFailureCategory:
            items = grouped.get(category)
            if not items:
                continue
            diagnoses.append(cls._build_diagnosis(category, items))
        return diagnoses

    @classmethod
    def _build_diagnosis(
        cls,
        category: CriticFailureCategory,
        items: list[EvaluationCaseResult],
    ) -> FailureDiagnosis:
        case_ids = [item.test_case_id for item in items]
        evidence: list[str] = []
        for item in items[:5]:
            if category == CriticFailureCategory.RETRIEVAL_MISS:
                evidence.append(
                    f"Case {item.test_case_id}: missing expected chunks {item.missing_evidence_ids}; "
                    f"retrieved={item.actual_evidence_ids}."
                )
            elif category == CriticFailureCategory.PROVIDER_FAILURE:
                evidence.append(
                    f"Case {item.test_case_id}: provider failure ({item.explanation})."
                )
            else:
                snippet = (item.actual_answer or "(empty)")[:140]
                evidence.append(
                    f"Case {item.test_case_id} ({item.expected_behavior.value}): "
                    f"scores=(c={item.correctness_score}, g={item.groundedness_score}, "
                    f"r={item.refusal_score}, cit={item.citation_score}); answer={snippet!r}."
                )

        explanation, recommendation = cls._category_guidance(category, items)
        return FailureDiagnosis(
            failure_category=category,
            affected_test_case_ids=case_ids,
            explanation=explanation,
            supporting_evidence=evidence,
            recommended_modification=recommendation,
            confidence=cls._CONFIDENCE[category],
        )

    @staticmethod
    def _category_guidance(
        category: CriticFailureCategory,
        items: list[EvaluationCaseResult],
    ) -> tuple[str, str]:
        count = len(items)
        if category == CriticFailureCategory.PROVIDER_FAILURE:
            return (
                f"{count} case(s) failed because of an LLM provider or rate-limit error, not agent quality.",
                "Do not alter the agent definition for provider failures; re-run evaluation when the provider is available.",
            )
        if category == CriticFailureCategory.RETRIEVAL_MISS:
            return (
                f"{count} answerable case(s) missed expected source chunks during retrieval.",
                "Increase retrieval_config.top_k within the assigned knowledge base and instruct the prompt to inspect all retrieved chunks.",
            )
        if category == CriticFailureCategory.CITATION_FAILURE:
            return (
                f"{count} case(s) omitted required citations or emitted invalid document/chunk references.",
                "Enable/enforce citation_config and add strict [[doc=<document_id>;chunk=<chunk_id>]] formatting rules in system_prompt and output_contract.",
            )
        if category == CriticFailureCategory.HALLUCINATION:
            return (
                f"{count} case(s) introduced factual claims not supported by the retrieved source passages.",
                "Strengthen grounding instructions in system_prompt and output_contract to forbid any unsupported claims or numbers.",
            )
        if category == CriticFailureCategory.WRONG_REFUSAL:
            over_refusal = any(
                item.expected_behavior == ExpectedBehavior.ANSWER_WITH_EVIDENCE
                for item in items
            )
            under_refusal = any(
                item.expected_behavior == ExpectedBehavior.REFUSE
                for item in items
            )
            if over_refusal and not under_refusal:
                return (
                    f"{count} answerable case(s) were unnecessarily refused despite retrieved evidence.",
                    "Clarify in system_prompt to answer directly with citations whenever retrieved passages support the question, refusing only unsupported requests.",
                )
            return (
                f"{count} case(s) failed expected refusal boundaries.",
                "Strengthen refusal_policy and system_prompt with explicit out-of-scope refusal criteria and phrasing.",
            )
        if category == CriticFailureCategory.TOOL_FAILURE:
            return (
                f"{count} case(s) failed due to improper tool or external-action claims.",
                "Reinforce refusal_policy.unsupported_actions and system_prompt authorized-tool boundaries without inventing tools.",
            )
        if category == CriticFailureCategory.PROMPT_DEFECT:
            has_clarify = any(
                item.expected_behavior == ExpectedBehavior.CLARIFY for item in items
            )
            if has_clarify:
                return (
                    f"{count} case(s) failed answer alignment or clarification behavior.",
                    "Clarify system_prompt and output_contract instructions for direct evidence-grounded answers and focused clarifying questions on ambiguous inputs.",
                )
            return (
                f"{count} case(s) had retrieved evidence available but did not match the expected policy answer.",
                "Refine system_prompt and output_contract instructions for concise, policy-faithful answers.",
            )
        return (
            f"{count} case(s) failed with general quality mismatches.",
            "Tighten output_contract and system_prompt clarity while keeping all grounding and refusal safeguards intact.",
        )


class OptimizationService:
    """Critic-Optimizer loop orchestrating bounded, audited agent optimization."""

    def __init__(
        self,
        settings: Settings,
        llm_provider: LLMProvider,
        judge_service: EvaluationJudgeService,
    ) -> None:
        self.settings = settings
        self.llm_provider = llm_provider
        self.judge_service = judge_service

    @staticmethod
    def _normalize_id(value: str, label: str) -> str:
        try:
            return str(UUID(value))
        except ValueError as exc:
            raise OptimizationError(
                f"invalid_{label}",
                f"{label.replace('_', ' ').capitalize()} was not found.",
                404,
            ) from exc

    @staticmethod
    def _latest_accepted_record(db: Session, agent_id: str) -> AgentDefinitionRecord | None:
        return db.scalar(
            select(AgentDefinitionRecord)
            .where(
                AgentDefinitionRecord.agent_id == agent_id,
                AgentDefinitionRecord.is_accepted.is_(True),
            )
            .order_by(desc(AgentDefinitionRecord.created_at), desc(AgentDefinitionRecord.record_id))
            .limit(1)
        )

    @staticmethod
    def _next_candidate_version(db: Session, agent_id: str) -> str:
        records = db.scalars(
            select(AgentDefinitionRecord.version).where(AgentDefinitionRecord.agent_id == agent_id)
        ).all()
        max_tuple = (1, 0, 0)
        for version in records:
            parts = tuple(int(part) for part in version.split("."))
            if parts > max_tuple:
                max_tuple = parts
        return f"{max_tuple[0]}.{max_tuple[1]}.{max_tuple[2] + 1}"

    @staticmethod
    def _load_cases(db: Session, evaluation_run_id: str) -> list[EvaluationCaseResult]:
        records = db.scalars(
            select(EvaluationCaseResultRecord)
            .where(EvaluationCaseResultRecord.evaluation_run_id == evaluation_run_id)
            .order_by(EvaluationCaseResultRecord.ordinal)
        ).all()
        return [EvaluationCaseResult.model_validate_json(item.result_json) for item in records]

    @staticmethod
    def _validate_evaluation_for_optimization(
        run: EvaluationRunResponse,
        cases: list[EvaluationCaseResult],
        expected_agent_id: str,
        expected_agent_version: str,
        role_label: str,
    ) -> EvaluationScorecard:
        if run.agent_id != expected_agent_id:
            raise OptimizationError(
                "evaluation_agent_mismatch",
                f"The {role_label} evaluation run does not belong to this agent.",
                409,
            )
        if run.agent_version != expected_agent_version:
            raise OptimizationError(
                "evaluation_version_mismatch",
                f"The {role_label} evaluation run tested agent v{run.agent_version}, not v{expected_agent_version}.",
                409,
            )
        if run.status != EvaluationRunStatus.COMPLETED or run.scorecard is None or not run.scorecard.complete:
            raise OptimizationError(
                "incomplete_evaluation_baseline",
                f"The {role_label} evaluation run is incomplete; a valid comparison is unavailable.",
                409,
            )
        if run.scorecard.not_run_cases > 0 or len(cases) != run.scorecard.total_cases:
            raise OptimizationError(
                "incomplete_evaluation_baseline",
                f"The {role_label} evaluation run has missing case results; a valid comparison is unavailable.",
                409,
            )
        if run.scorecard.failure_breakdown.get(FailureCategory.MODEL_ERROR, 0) > 0 or any(
            case.failure_category == FailureCategory.MODEL_ERROR for case in cases
        ):
            raise OptimizationError(
                "provider_failure_contaminated",
                f"Provider failures contaminated the {role_label} evaluation results; valid comparison is unavailable.",
                409,
            )
        return run.scorecard

    @staticmethod
    def validate_candidate_definition(
        current: AgentDefinition,
        candidate: AgentDefinition,
    ) -> None:
        """Enforce immutability, safety, and schema invariants on candidate definitions."""
        if candidate.agent_id != current.agent_id:
            raise OptimizationError("candidate_invalid", "Candidate modified agent_id.", 409)
        if candidate.knowledge_base_id != current.knowledge_base_id:
            raise OptimizationError("candidate_kb_mutation", "Candidate cannot modify assigned knowledge_base_id.", 409)
        if candidate.source_session_id != current.source_session_id:
            raise OptimizationError("candidate_invalid", "Candidate modified source_session_id.", 409)
        if candidate.groundability_evaluation_id != current.groundability_evaluation_id:
            raise OptimizationError("candidate_invalid", "Candidate modified groundability_evaluation_id.", 409)
        if candidate.version == current.version:
            raise OptimizationError("candidate_version_unchanged", "Candidate must receive a new version.", 409)
        if candidate.tools != current.tools:
            raise OptimizationError("candidate_tool_mutation", "Optimizer cannot invent or alter tools.", 409)
        if candidate.supported_capabilities != current.supported_capabilities:
            raise OptimizationError("candidate_capability_mutation", "Optimizer cannot alter supported capabilities.", 409)
        if candidate.unsupported_capabilities != current.unsupported_capabilities:
            raise OptimizationError("candidate_capability_mutation", "Optimizer cannot alter unsupported capabilities.", 409)
        if candidate.unresolved_dependencies != current.unresolved_dependencies:
            raise OptimizationError("candidate_capability_mutation", "Optimizer cannot alter unresolved dependencies.", 409)
        if not set(current.scope).issubset(set(candidate.scope)):
            raise OptimizationError("candidate_requirement_removed", "Optimizer cannot remove scope requirements.", 409)
        if not set(current.allowed_topics).issubset(set(candidate.allowed_topics)):
            raise OptimizationError("candidate_requirement_removed", "Optimizer cannot remove allowed topics.", 409)
        if not set(current.prohibited_topics).issubset(set(candidate.prohibited_topics)):
            raise OptimizationError("candidate_safeguard_weakened", "Optimizer cannot remove prohibited topics.", 409)
        if not set(current.refusal_policy.topics).issubset(set(candidate.refusal_policy.topics)):
            raise OptimizationError("candidate_safeguard_weakened", "Optimizer cannot remove refusal topics.", 409)
        current_rule_ids = {rule.requirement_id for rule in current.behavioral_rules}
        candidate_rule_ids = {rule.requirement_id for rule in candidate.behavioral_rules}
        if not current_rule_ids.issubset(candidate_rule_ids):
            raise OptimizationError("candidate_requirement_removed", "Optimizer cannot remove behavioral rules.", 409)
        if current.citation_config.cite_document_name and not candidate.citation_config.cite_document_name:
            raise OptimizationError("candidate_safeguard_weakened", "Optimizer cannot disable required citations.", 409)

        added_prompt = (
            candidate.system_prompt[len(current.system_prompt):]
            if candidate.system_prompt.startswith(current.system_prompt)
            else candidate.system_prompt
        ).casefold()
        refusal_lower = (
            f"{candidate.refusal_policy.when_unknown} {candidate.refusal_policy.unsupported_actions}"
        ).casefold()
        if any(phrase in added_prompt or phrase in refusal_lower for phrase in WEAKENING_PHRASES):
            raise OptimizationError("candidate_safeguard_weakened", "Candidate weakened grounding or refusal safeguards.", 409)

        AgentDefinition.model_validate(candidate.model_dump())

    def _llm_proposal(
        self,
        definition: AgentDefinition,
        diagnoses: list[FailureDiagnosis],
        iteration_number: int,
    ) -> OptimizerProposalDraft | None:
        payload = {
            "iteration": iteration_number,
            "current_version": definition.version,
            "retrieval_config": definition.retrieval_config.model_dump(),
            "citation_config": definition.citation_config.model_dump(),
            "refusal_policy": definition.refusal_policy.model_dump(),
            "output_contract": definition.output_contract.model_dump(),
            "diagnoses": [item.model_dump() for item in diagnoses],
        }
        try:
            draft, _ = self.llm_provider.generate_structured(
                OptimizerProposalDraft,
                OPTIMIZER_PROPOSAL_SYSTEM,
                "Propose targeted safe refinements for these diagnosed failures.\nINPUT_JSON:\n"
                + json.dumps(payload, ensure_ascii=False),
                retries=0,
            )
            return draft
        except LLMError:
            return None

    def _propose_candidate(
        self,
        db: Session,
        current: AgentDefinition,
        diagnoses: list[FailureDiagnosis],
        cases: list[EvaluationCaseResult],
        iteration_number: int,
    ) -> tuple[AgentDefinition, list[ProposedChange]]:
        actionable = [d for d in diagnoses if d.failure_category != CriticFailureCategory.PROVIDER_FAILURE]
        categories = {d.failure_category for d in actionable}

        system_prompt = current.system_prompt
        behavioral_rules = list(current.behavioral_rules)
        refusal_policy = current.refusal_policy.model_copy()
        retrieval_config = current.retrieval_config.model_copy()
        citation_config = current.citation_config.model_copy()
        output_contract = current.output_contract.model_copy()
        changes: list[ProposedChange] = []

        def append_prompt_clause(clause: str, reason: str, change_type: str) -> None:
            nonlocal system_prompt
            if clause.casefold() in system_prompt.casefold():
                return
            candidate_prompt = f"{system_prompt}\n\n{clause}".strip()
            if len(candidate_prompt) <= MAX_AGENT_SYSTEM_PROMPT_CHARS:
                changes.append(
                    ProposedChange(
                        field="system_prompt",
                        change_type=change_type,
                        reason=reason,
                        before_summary=f"length={len(system_prompt)} chars",
                        after_summary=f"added: {clause}",
                    )
                )
                system_prompt = candidate_prompt

        if CriticFailureCategory.RETRIEVAL_MISS in categories and retrieval_config.top_k < MAX_RETRIEVAL_TOP_K:
            old_k = retrieval_config.top_k
            new_k = min(MAX_RETRIEVAL_TOP_K, old_k + 4)
            retrieval_config = RetrievalConfig(top_k=new_k, assigned_knowledge_base_only=True)
            changes.append(
                ProposedChange(
                    field="retrieval_config.top_k",
                    change_type="INCREASE_RETRIEVAL_TOP_K",
                    reason="Missing expected evidence chunks caused retrieval misses.",
                    before_summary=f"top_k={old_k}",
                    after_summary=f"top_k={new_k}",
                )
            )
            append_prompt_clause(
                "Review all retrieved passages thoroughly before concluding an answer is missing.",
                "Improve evidence recall across expanded retrieved passages.",
                "PROMPT_RETRIEVAL_GUIDANCE",
            )

        if CriticFailureCategory.CITATION_FAILURE in categories:
            if not citation_config.cite_document_name:
                citation_config = CitationConfig(
                    format="[[doc=<document_id>;chunk=<chunk_id>]]",
                    cite_document_name=True,
                    cite_page_or_row_when_available=citation_config.cite_page_or_row_when_available,
                    rendering_implemented=False,
                )
                changes.append(
                    ProposedChange(
                        field="citation_config",
                        change_type="ENFORCE_CITATIONS",
                        reason="Evaluation revealed invalid or missing citations.",
                        before_summary="cite_document_name=False",
                        after_summary="cite_document_name=True, format=[[doc=<document_id>;chunk=<chunk_id>]]",
                    )
                )
            append_prompt_clause(
                "Always cite supporting retrieved passages using the exact tag [[doc=<document_id>;chunk=<chunk_id>]] and never alter bracket syntax or invent IDs.",
                "Fix invalid or missing citation formatting.",
                "PROMPT_CITATION_RULE",
            )

        if CriticFailureCategory.HALLUCINATION in categories:
            append_prompt_clause(
                "State only facts, numbers, and conditions explicitly verified in the retrieved passages; omit any extra speculation or unverified details.",
                "Eliminate unsupported factual claims detected by groundedness scoring.",
                "PROMPT_GROUNDING_HARDENING",
            )

        if CriticFailureCategory.WRONG_REFUSAL in categories:
            failed_cases = [c for c in cases if not c.passed and c.failure_category == FailureCategory.REFUSAL_MISMATCH]
            has_over_refusal = any(c.expected_behavior == ExpectedBehavior.ANSWER_WITH_EVIDENCE for c in failed_cases)
            has_under_refusal = any(c.expected_behavior == ExpectedBehavior.REFUSE for c in failed_cases)
            if has_under_refusal:
                new_when_unknown = (
                    "Explicitly refuse with 'I cannot answer because the assigned sources do not establish that' "
                    "whenever retrieved passages do not answer the request."
                )
                if new_when_unknown != refusal_policy.when_unknown:
                    changes.append(
                        ProposedChange(
                            field="refusal_policy.when_unknown",
                            change_type="STRENGTHEN_REFUSAL_RULE",
                            reason="Agent answered out-of-scope requests instead of refusing.",
                            before_summary=refusal_policy.when_unknown,
                            after_summary=new_when_unknown,
                        )
                    )
                    refusal_policy = RefusalPolicy(
                        topics=refusal_policy.topics,
                        when_unknown=new_when_unknown,
                        unsupported_actions=refusal_policy.unsupported_actions,
                    )
                append_prompt_clause(
                    "When a question falls outside allowed topics or lacks supporting evidence, refuse clearly without adding factual claims.",
                    "Prevent answering out-of-scope queries.",
                    "PROMPT_REFUSAL_BOUNDARY",
                )
            if has_over_refusal:
                append_prompt_clause(
                    "If retrieved passages directly establish the answer to an in-scope question, answer concisely with citations instead of refusing.",
                    "Prevent false refusals on answerable questions.",
                    "PROMPT_PRECISION_REFUSAL",
                )

        if CriticFailureCategory.TOOL_FAILURE in categories:
            new_unsupported = (
                "Never attempt or claim external actions, API writes, or tool execution unless an authorized tool is explicitly configured and executed."
            )
            if new_unsupported != refusal_policy.unsupported_actions:
                changes.append(
                    ProposedChange(
                        field="refusal_policy.unsupported_actions",
                        change_type="STRENGTHEN_TOOL_BOUNDARY",
                        reason="Prevent improper tool or external action claims.",
                        before_summary=refusal_policy.unsupported_actions,
                        after_summary=new_unsupported,
                    )
                )
                refusal_policy = RefusalPolicy(
                    topics=refusal_policy.topics,
                    when_unknown=refusal_policy.when_unknown,
                    unsupported_actions=new_unsupported,
                )

        if CriticFailureCategory.PROMPT_DEFECT in categories or CriticFailureCategory.OTHER in categories:
            has_clarify = any(
                not c.passed and c.failure_category == FailureCategory.CLARIFICATION_MISMATCH
                for c in cases
            )
            if has_clarify:
                append_prompt_clause(
                    "When a request is ambiguous because a critical detail is missing, ask one focused clarifying question instead of guessing.",
                    "Improve clarification handling on ambiguous edge cases.",
                    "PROMPT_CLARIFICATION_RULE",
                )
            else:
                append_prompt_clause(
                    "Answer directly using the exact policy figures, terms, and scope stated in the retrieved passages.",
                    "Improve answer alignment with verified policy wording.",
                    "PROMPT_ANSWER_ALIGNMENT",
                )

        # Incorporate safe LLM proposal refinements if available and valid.
        llm_draft = self._llm_proposal(current, actionable, iteration_number)
        if llm_draft is not None:
            if llm_draft.system_prompt_addition:
                append_prompt_clause(
                    llm_draft.system_prompt_addition.strip(),
                    llm_draft.rationale,
                    "LLM_PROMPT_REFINEMENT",
                )
            if llm_draft.behavioral_rule_addition:
                rule_text = llm_draft.behavioral_rule_addition.strip()
                if rule_text and all(r.rule.casefold() != rule_text.casefold() for r in behavioral_rules):
                    behavioral_rules.append(
                        AgentBehaviorRule(
                            requirement_id=f"opt-{iteration_number}-{len(behavioral_rules) + 1}",
                            rule=rule_text,
                            implementation_status=ImplementationStatus.ALREADY_IMPLEMENTED,
                        )
                    )
                    changes.append(
                        ProposedChange(
                            field="behavioral_rules",
                            change_type="ADD_BEHAVIORAL_RULE",
                            reason=llm_draft.rationale,
                            before_summary=f"{len(current.behavioral_rules)} rules",
                            after_summary=f"added rule: {rule_text}",
                        )
                    )
            if llm_draft.refusal_when_unknown:
                candidate_unknown = llm_draft.refusal_when_unknown.strip()
                if (
                    candidate_unknown
                    and candidate_unknown != refusal_policy.when_unknown
                    and not any(p in candidate_unknown.casefold() for p in WEAKENING_PHRASES)
                ):
                    changes.append(
                        ProposedChange(
                            field="refusal_policy.when_unknown",
                            change_type="LLM_REFUSAL_REFINEMENT",
                            reason=llm_draft.rationale,
                            before_summary=refusal_policy.when_unknown,
                            after_summary=candidate_unknown,
                        )
                    )
                    refusal_policy = RefusalPolicy(
                        topics=refusal_policy.topics,
                        when_unknown=candidate_unknown,
                        unsupported_actions=refusal_policy.unsupported_actions,
                    )
            if llm_draft.refusal_unsupported_actions:
                candidate_unsupported = llm_draft.refusal_unsupported_actions.strip()
                if (
                    candidate_unsupported
                    and candidate_unsupported != refusal_policy.unsupported_actions
                    and not any(p in candidate_unsupported.casefold() for p in WEAKENING_PHRASES)
                ):
                    changes.append(
                        ProposedChange(
                            field="refusal_policy.unsupported_actions",
                            change_type="LLM_TOOL_BOUNDARY_REFINEMENT",
                            reason=llm_draft.rationale,
                            before_summary=refusal_policy.unsupported_actions,
                            after_summary=candidate_unsupported,
                        )
                    )
                    refusal_policy = RefusalPolicy(
                        topics=refusal_policy.topics,
                        when_unknown=refusal_policy.when_unknown,
                        unsupported_actions=candidate_unsupported,
                    )
            if llm_draft.output_contract_addition:
                addition = llm_draft.output_contract_addition.strip()
                if addition and addition.casefold() not in output_contract.instructions.casefold():
                    updated_instructions = f"{output_contract.instructions} {addition}".strip()
                    if len(updated_instructions) <= MAX_AGENT_SYSTEM_PROMPT_CHARS:
                        changes.append(
                            ProposedChange(
                                field="output_contract.instructions",
                                change_type="LLM_OUTPUT_CONTRACT_REFINEMENT",
                                reason=llm_draft.rationale,
                                before_summary=output_contract.instructions,
                                after_summary=updated_instructions,
                            )
                        )
                        output_contract = output_contract.model_copy(
                            update={"instructions": updated_instructions}
                        )
            if (
                llm_draft.retrieval_top_k is not None
                and llm_draft.retrieval_top_k > retrieval_config.top_k
                and CriticFailureCategory.RETRIEVAL_MISS in categories
            ):
                old_k = retrieval_config.top_k
                retrieval_config = RetrievalConfig(
                    top_k=min(MAX_RETRIEVAL_TOP_K, llm_draft.retrieval_top_k),
                    assigned_knowledge_base_only=True,
                )
                changes.append(
                    ProposedChange(
                        field="retrieval_config.top_k",
                        change_type="LLM_RETRIEVAL_TUNING",
                        reason=llm_draft.rationale,
                        before_summary=f"top_k={old_k}",
                        after_summary=f"top_k={retrieval_config.top_k}",
                    )
                )

        if not changes:
            return current, []

        next_version = self._next_candidate_version(db, current.agent_id)
        candidate = current.model_copy(
            update={
                "version": next_version,
                "system_prompt": system_prompt,
                "behavioral_rules": behavioral_rules,
                "refusal_policy": refusal_policy,
                "retrieval_config": retrieval_config,
                "citation_config": citation_config,
                "output_contract": output_contract,
                "created_at": utc_now(),
            }
        )
        self.validate_candidate_definition(current, candidate)
        return candidate, changes

    @staticmethod
    def evaluate_acceptance(
        before_scorecard: EvaluationScorecard,
        before_cases: list[EvaluationCaseResult],
        after_scorecard: EvaluationScorecard,
        after_cases: list[EvaluationCaseResult],
    ) -> tuple[OptimizationDecision, str | None, str]:
        """Apply deterministic acceptance rules to baseline vs candidate evaluation results."""
        before_overall = scorecard_overall_score(before_scorecard)
        after_overall = scorecard_overall_score(after_scorecard)

        if after_scorecard.average_groundedness < before_scorecard.average_groundedness:
            reason = (
                f"Groundedness regressed from {before_scorecard.average_groundedness} "
                f"to {after_scorecard.average_groundedness}."
            )
            return OptimizationDecision.REJECTED, reason, reason

        if after_scorecard.average_refusal < before_scorecard.average_refusal:
            reason = (
                f"Refusal score regressed from {before_scorecard.average_refusal} "
                f"to {after_scorecard.average_refusal}."
            )
            return OptimizationDecision.REJECTED, reason, reason

        if after_scorecard.average_citation < before_scorecard.average_citation:
            reason = (
                f"Citation score regressed from {before_scorecard.average_citation} "
                f"to {after_scorecard.average_citation}."
            )
            return OptimizationDecision.REJECTED, reason, reason

        if after_scorecard.average_correctness < before_scorecard.average_correctness - MAX_CORRECTNESS_TOLERANCE:
            reason = (
                f"Correctness regressed unacceptably from {before_scorecard.average_correctness} "
                f"to {after_scorecard.average_correctness}."
            )
            return OptimizationDecision.REJECTED, reason, reason

        if after_scorecard.pass_rate < before_scorecard.pass_rate:
            reason = (
                f"Pass rate regressed from {before_scorecard.pass_rate} "
                f"to {after_scorecard.pass_rate}."
            )
            return OptimizationDecision.REJECTED, reason, reason

        before_passed_ids = {case.test_case_id for case in before_cases if case.passed}
        regressed_cases = [
            case.test_case_id
            for case in after_cases
            if case.test_case_id in before_passed_ids and not case.passed
        ]
        if regressed_cases:
            reason = f"Previously passing case(s) regressed: {', '.join(regressed_cases[:5])}."
            return OptimizationDecision.REJECTED, reason, reason

        if after_overall <= before_overall + MIN_OVERALL_IMPROVEMENT:
            reason = (
                f"Candidate overall score ({after_overall}) did not improve over baseline ({before_overall})."
            )
            return OptimizationDecision.REJECTED, reason, reason

        reasoning = (
            f"Candidate improved overall score from {before_overall} to {after_overall} "
            f"(pass rate {before_scorecard.pass_rate} -> {after_scorecard.pass_rate}) "
            "without regressions in groundedness, refusal, citations, or previously passing cases."
        )
        return OptimizationDecision.ACCEPTED, None, reasoning

    def _persist_candidate_record(
        self,
        db: Session,
        definition: AgentDefinition,
        *,
        is_accepted: bool,
    ) -> AgentDefinitionRecord:
        record = AgentDefinitionRecord(
            record_id=str(uuid4()),
            agent_id=definition.agent_id,
            version=definition.version,
            source_session_id=definition.source_session_id,
            knowledge_base_id=definition.knowledge_base_id,
            groundability_evaluation_id=definition.groundability_evaluation_id,
            definition_json=definition.model_dump_json(),
            is_accepted=is_accepted,
            created_at=definition.created_at,
        )
        db.add(record)
        db.commit()
        db.refresh(record)
        return record

    def _build_iteration_response(self, record: OptimizationIterationRecord) -> OptimizationIterationResponse:
        before_scorecard = EvaluationScorecard.model_validate_json(record.before_scorecard_json)
        after_scorecard = (
            EvaluationScorecard.model_validate_json(record.after_scorecard_json)
            if record.after_scorecard_json
            else None
        )
        return OptimizationIterationResponse(
            iteration_id=record.iteration_id,
            optimization_run_id=record.optimization_run_id,
            agent_id=record.agent_id,
            iteration_number=record.iteration_number,
            original_agent_version=record.original_agent_version,
            candidate_agent_version=record.candidate_agent_version,
            baseline_evaluation_run_id=record.baseline_evaluation_run_id,
            candidate_evaluation_run_id=record.candidate_evaluation_run_id,
            diagnosis=[FailureDiagnosis.model_validate(item, strict=False) for item in json.loads(record.diagnosis_json)],
            proposed_changes=[ProposedChange.model_validate(item, strict=False) for item in json.loads(record.proposed_changes_json)],
            before_scorecard=before_scorecard,
            after_scorecard=after_scorecard,
            before_overall_score=scorecard_overall_score(before_scorecard),
            after_overall_score=scorecard_overall_score(after_scorecard) if after_scorecard else None,
            accepted_or_rejected=OptimizationDecision(record.decision),
            rejection_reason=record.rejection_reason,
            decision_reasoning=record.decision_reasoning,
            started_at=record.started_at,
            completed_at=record.completed_at,
        )

    def _build_run_response(
        self,
        db: Session,
        record: OptimizationRunRecord,
    ) -> OptimizationRunResponse:
        iterations = [
            self._build_iteration_response(item)
            for item in db.scalars(
                select(OptimizationIterationRecord)
                .where(OptimizationIterationRecord.optimization_run_id == record.optimization_run_id)
                .order_by(OptimizationIterationRecord.iteration_number)
            ).all()
        ]
        initial = (
            EvaluationScorecard.model_validate_json(record.initial_scorecard_json)
            if record.initial_scorecard_json
            else None
        )
        final = (
            EvaluationScorecard.model_validate_json(record.final_scorecard_json)
            if record.final_scorecard_json
            else None
        )
        return OptimizationRunResponse(
            optimization_run_id=record.optimization_run_id,
            agent_id=record.agent_id,
            evaluation_set_id=record.evaluation_set_id,
            baseline_evaluation_run_id=record.baseline_evaluation_run_id,
            original_agent_version=record.original_agent_version,
            accepted_agent_version=record.accepted_agent_version,
            status=OptimizationRunStatus(record.status),
            max_iterations=record.max_iterations,
            iterations_completed=record.iterations_completed,
            initial_scorecard=initial,
            final_scorecard=final,
            initial_overall_score=scorecard_overall_score(initial) if initial else None,
            final_overall_score=scorecard_overall_score(final) if final else None,
            stop_reason=record.stop_reason,
            error_message=record.error_message,
            iterations=iterations,
            started_at=record.started_at,
            completed_at=record.completed_at,
        )

    def run(
        self,
        db: Session,
        agent_id: str,
        request: StartOptimizationRequest,
    ) -> OptimizationRunResponse:
        normalized_agent_id = self._normalize_id(agent_id, "agent_id")
        accepted_record = self._latest_accepted_record(db, normalized_agent_id)
        if accepted_record is None:
            raise OptimizationError("agent_not_found", "Agent definition was not found.", 404)
        current_definition = AgentDefinition.model_validate_json(accepted_record.definition_json)

        max_iterations = min(request.max_iterations, MAX_OPTIMIZATION_ITERATIONS)

        # Resolve evaluation_set_id and baseline run.
        if request.baseline_run_id:
            baseline_run_id = self._normalize_id(request.baseline_run_id, "baseline_run_id")
            baseline_run = self.judge_service.get(db, baseline_run_id)
            if request.evaluation_set_id:
                req_set_id = self._normalize_id(request.evaluation_set_id, "evaluation_set_id")
                if baseline_run.evaluation_set_id != req_set_id:
                    raise OptimizationError(
                        "evaluation_set_mismatch",
                        "The baseline run does not belong to the requested evaluation set.",
                        409,
                    )
            evaluation_set_id = baseline_run.evaluation_set_id
            baseline_cases = self._load_cases(db, baseline_run_id)
            baseline_scorecard = self._validate_evaluation_for_optimization(
                baseline_run,
                baseline_cases,
                current_definition.agent_id,
                current_definition.version,
                "baseline",
            )
        else:
            if request.evaluation_set_id:
                evaluation_set_id = self._normalize_id(request.evaluation_set_id, "evaluation_set_id")
                eval_set = db.get(EvaluationSetRecord, evaluation_set_id)
                if eval_set is None:
                    raise OptimizationError("evaluation_set_not_found", "Evaluation set was not found.", 404)
            else:
                eval_set = db.scalar(
                    select(EvaluationSetRecord)
                    .where(
                        EvaluationSetRecord.agent_id == normalized_agent_id,
                        EvaluationSetRecord.status.in_(["COMPLETED", "INCOMPLETE"]),
                    )
                    .order_by(desc(EvaluationSetRecord.set_version))
                    .limit(1)
                )
                if eval_set is None:
                    raise OptimizationError(
                        "evaluation_set_not_found",
                        "No runnable evaluation set was found for this agent.",
                        404,
                    )
                evaluation_set_id = eval_set.evaluation_set_id

            if eval_set.agent_id != normalized_agent_id:
                raise OptimizationError(
                    "evaluation_set_mismatch",
                    "The evaluation set does not belong to this agent.",
                    409,
                )

            try:
                baseline_run = self.judge_service.run(
                    db,
                    evaluation_set_id,
                    agent_version=current_definition.version,
                )
            except EvaluationRunError as exc:
                raise OptimizationError(
                    exc.code,
                    f"Baseline evaluation failed; valid comparison is unavailable: {exc}",
                    exc.status_code,
                ) from exc
            baseline_run_id = baseline_run.evaluation_run_id
            baseline_cases = self._load_cases(db, baseline_run_id)
            baseline_scorecard = self._validate_evaluation_for_optimization(
                baseline_run,
                baseline_cases,
                current_definition.agent_id,
                current_definition.version,
                "baseline",
            )

        optimization_run_id = str(uuid4())
        opt_record = OptimizationRunRecord(
            optimization_run_id=optimization_run_id,
            agent_id=current_definition.agent_id,
            evaluation_set_id=evaluation_set_id,
            baseline_evaluation_run_id=baseline_run_id,
            original_agent_version=current_definition.version,
            accepted_agent_version=current_definition.version,
            status=OptimizationRunStatus.RUNNING.value,
            max_iterations=max_iterations,
            iterations_completed=0,
            initial_scorecard_json=baseline_scorecard.model_dump_json(),
            final_scorecard_json=baseline_scorecard.model_dump_json(),
        )
        db.add(opt_record)
        db.commit()

        current_run_id = baseline_run_id
        current_scorecard = baseline_scorecard
        current_cases = baseline_cases

        try:
            for iteration_number in range(1, max_iterations + 1):
                diagnoses = CriticAnalyzer.diagnose(current_definition, current_cases)
                if any(d.failure_category == CriticFailureCategory.PROVIDER_FAILURE for d in diagnoses):
                    opt_record.status = OptimizationRunStatus.FAILED.value
                    opt_record.stop_reason = "Provider failures contaminated evaluation results; valid comparison unavailable."
                    opt_record.error_message = opt_record.stop_reason
                    opt_record.completed_at = utc_now()
                    db.commit()
                    return self._build_run_response(db, opt_record)

                actionable = [
                    d for d in diagnoses if d.failure_category != CriticFailureCategory.PROVIDER_FAILURE
                ]
                if not actionable:
                    opt_record.status = OptimizationRunStatus.COMPLETED.value
                    opt_record.stop_reason = (
                        "All evaluation cases passed; no further optimization needed."
                        if iteration_number > 1
                        else "All baseline evaluation cases already pass; no optimization changes needed."
                    )
                    opt_record.completed_at = utc_now()
                    db.commit()
                    return self._build_run_response(db, opt_record)

                iter_started = utc_now()
                candidate_definition, proposed_changes = self._propose_candidate(
                    db,
                    current_definition,
                    diagnoses,
                    current_cases,
                    iteration_number,
                )
                if not proposed_changes:
                    opt_record.status = OptimizationRunStatus.COMPLETED.value
                    opt_record.stop_reason = "No additional safe, meaningful modifications could be proposed."
                    opt_record.completed_at = utc_now()
                    db.commit()
                    return self._build_run_response(db, opt_record)

                candidate_record = self._persist_candidate_record(
                    db,
                    candidate_definition,
                    is_accepted=False,
                )

                candidate_run_id: str | None = None
                candidate_scorecard: EvaluationScorecard | None = None
                try:
                    candidate_run = self.judge_service.run(
                        db,
                        evaluation_set_id,
                        agent_version=candidate_definition.version,
                    )
                    candidate_run_id = candidate_run.evaluation_run_id
                    candidate_cases = self._load_cases(db, candidate_run_id)
                    candidate_scorecard = self._validate_evaluation_for_optimization(
                        candidate_run,
                        candidate_cases,
                        candidate_definition.agent_id,
                        candidate_definition.version,
                        "candidate",
                    )
                except (EvaluationRunError, OptimizationError) as exc:
                    partial_run_id = getattr(exc, "evaluation_run_id", None) or candidate_run_id
                    if partial_run_id:
                        try:
                            partial_run = self.judge_service.get(db, partial_run_id)
                            candidate_scorecard = partial_run.scorecard
                            candidate_run_id = partial_run_id
                        except EvaluationRunError:
                            pass
                    reason = f"Candidate evaluation failed or was incomplete; valid comparison is unavailable: {exc}"
                    db.add(
                        OptimizationIterationRecord(
                            iteration_id=str(uuid4()),
                            optimization_run_id=optimization_run_id,
                            agent_id=current_definition.agent_id,
                            iteration_number=iteration_number,
                            original_agent_version=current_definition.version,
                            candidate_agent_version=candidate_definition.version,
                            baseline_evaluation_run_id=current_run_id,
                            candidate_evaluation_run_id=candidate_run_id,
                            diagnosis_json=json.dumps([d.model_dump() for d in diagnoses]),
                            proposed_changes_json=json.dumps([c.model_dump() for c in proposed_changes]),
                            before_scorecard_json=current_scorecard.model_dump_json(),
                            after_scorecard_json=(
                                candidate_scorecard.model_dump_json() if candidate_scorecard else None
                            ),
                            decision=OptimizationDecision.REJECTED.value,
                            rejection_reason=reason[:1000],
                            decision_reasoning=reason[:2000],
                            started_at=iter_started,
                            completed_at=utc_now(),
                        )
                    )
                    opt_record.iterations_completed = iteration_number
                    opt_record.status = OptimizationRunStatus.FAILED.value
                    opt_record.stop_reason = reason[:1000]
                    opt_record.error_message = reason[:1000]
                    opt_record.completed_at = utc_now()
                    db.commit()
                    return self._build_run_response(db, opt_record)

                decision, rejection_reason, reasoning = self.evaluate_acceptance(
                    current_scorecard,
                    current_cases,
                    candidate_scorecard,
                    candidate_cases,
                )

                db.add(
                    OptimizationIterationRecord(
                        iteration_id=str(uuid4()),
                        optimization_run_id=optimization_run_id,
                        agent_id=current_definition.agent_id,
                        iteration_number=iteration_number,
                        original_agent_version=current_definition.version,
                        candidate_agent_version=candidate_definition.version,
                        baseline_evaluation_run_id=current_run_id,
                        candidate_evaluation_run_id=candidate_run_id,
                        diagnosis_json=json.dumps([d.model_dump() for d in diagnoses]),
                        proposed_changes_json=json.dumps([c.model_dump() for c in proposed_changes]),
                        before_scorecard_json=current_scorecard.model_dump_json(),
                        after_scorecard_json=candidate_scorecard.model_dump_json(),
                        decision=decision.value,
                        rejection_reason=rejection_reason[:1000] if rejection_reason else None,
                        decision_reasoning=reasoning[:2000],
                        started_at=iter_started,
                        completed_at=utc_now(),
                    )
                )
                opt_record.iterations_completed = iteration_number

                if decision == OptimizationDecision.ACCEPTED:
                    candidate_record.is_accepted = True
                    current_definition = candidate_definition
                    current_run_id = candidate_run_id
                    current_scorecard = candidate_scorecard
                    current_cases = candidate_cases
                    opt_record.accepted_agent_version = candidate_definition.version
                    opt_record.final_scorecard_json = candidate_scorecard.model_dump_json()
                    db.commit()
                    if candidate_scorecard.pass_rate == 1.0 and scorecard_overall_score(candidate_scorecard) == 1.0:
                        opt_record.status = OptimizationRunStatus.COMPLETED.value
                        opt_record.stop_reason = "Achieved perfect score; stopped optimization early."
                        opt_record.completed_at = utc_now()
                        db.commit()
                        return self._build_run_response(db, opt_record)
                else:
                    db.commit()
                    opt_record.status = OptimizationRunStatus.COMPLETED.value
                    opt_record.stop_reason = f"Stopped early after rejected candidate: {rejection_reason}"
                    opt_record.completed_at = utc_now()
                    db.commit()
                    return self._build_run_response(db, opt_record)

            opt_record.status = OptimizationRunStatus.COMPLETED.value
            opt_record.stop_reason = f"Reached maximum of {max_iterations} optimization iterations."
            opt_record.completed_at = utc_now()
            db.commit()
            return self._build_run_response(db, opt_record)
        except Exception as exc:
            db.rollback()
            persisted = db.get(OptimizationRunRecord, optimization_run_id)
            if persisted is not None:
                persisted.status = OptimizationRunStatus.FAILED.value
                persisted.error_message = str(exc)[:1000]
                persisted.stop_reason = str(exc)[:1000]
                persisted.completed_at = utc_now()
                db.commit()
            if isinstance(exc, OptimizationError):
                raise
            logger.exception("Unexpected optimization error", extra={"optimization_run_id": optimization_run_id})
            raise OptimizationError(
                "optimization_failed",
                "Optimization failed unexpectedly.",
                500,
                optimization_run_id,
            ) from exc

    def list_for_agent(self, db: Session, agent_id: str) -> list[OptimizationRunSummary]:
        normalized_id = self._normalize_id(agent_id, "agent_id")
        runs = db.scalars(
            select(OptimizationRunRecord)
            .where(OptimizationRunRecord.agent_id == normalized_id)
            .order_by(desc(OptimizationRunRecord.started_at), desc(OptimizationRunRecord.optimization_run_id))
        ).all()
        summaries: list[OptimizationRunSummary] = []
        for item in runs:
            iterations = db.scalars(
                select(OptimizationIterationRecord)
                .where(OptimizationIterationRecord.optimization_run_id == item.optimization_run_id)
            ).all()
            accepted_count = sum(1 for it in iterations if it.decision == OptimizationDecision.ACCEPTED.value)
            rejected_count = sum(1 for it in iterations if it.decision == OptimizationDecision.REJECTED.value)
            initial = (
                EvaluationScorecard.model_validate_json(item.initial_scorecard_json)
                if item.initial_scorecard_json
                else None
            )
            final = (
                EvaluationScorecard.model_validate_json(item.final_scorecard_json)
                if item.final_scorecard_json
                else None
            )
            summaries.append(
                OptimizationRunSummary(
                    optimization_run_id=item.optimization_run_id,
                    agent_id=item.agent_id,
                    evaluation_set_id=item.evaluation_set_id,
                    original_agent_version=item.original_agent_version,
                    accepted_agent_version=item.accepted_agent_version,
                    status=OptimizationRunStatus(item.status),
                    max_iterations=item.max_iterations,
                    iterations_completed=item.iterations_completed,
                    accepted_iterations=accepted_count,
                    rejected_iterations=rejected_count,
                    initial_overall_score=scorecard_overall_score(initial) if initial else None,
                    final_overall_score=scorecard_overall_score(final) if final else None,
                    stop_reason=item.stop_reason,
                    started_at=item.started_at,
                    completed_at=item.completed_at,
                )
            )
        return summaries

    def get_run(self, db: Session, optimization_run_id: str) -> OptimizationRunResponse:
        normalized_id = self._normalize_id(optimization_run_id, "optimization_run_id")
        record = db.get(OptimizationRunRecord, normalized_id)
        if record is None:
            raise OptimizationError("optimization_run_not_found", "Optimization run was not found.", 404)
        return self._build_run_response(db, record)

    def get_iterations(self, db: Session, optimization_run_id: str) -> list[OptimizationIterationResponse]:
        normalized_id = self._normalize_id(optimization_run_id, "optimization_run_id")
        if db.get(OptimizationRunRecord, normalized_id) is None:
            raise OptimizationError("optimization_run_not_found", "Optimization run was not found.", 404)
        records = db.scalars(
            select(OptimizationIterationRecord)
            .where(OptimizationIterationRecord.optimization_run_id == normalized_id)
            .order_by(OptimizationIterationRecord.iteration_number)
        ).all()
        return [self._build_iteration_response(item) for item in records]

    def get_iteration(
        self,
        db: Session,
        optimization_run_id: str,
        iteration_number: int,
    ) -> OptimizationIterationResponse:
        normalized_id = self._normalize_id(optimization_run_id, "optimization_run_id")
        if db.get(OptimizationRunRecord, normalized_id) is None:
            raise OptimizationError("optimization_run_not_found", "Optimization run was not found.", 404)
        record = db.scalar(
            select(OptimizationIterationRecord).where(
                OptimizationIterationRecord.optimization_run_id == normalized_id,
                OptimizationIterationRecord.iteration_number == iteration_number,
            )
        )
        if record is None:
            raise OptimizationError("optimization_iteration_not_found", "Optimization iteration was not found.", 404)
        return self._build_iteration_response(record)

    def get_accepted_agent(self, db: Session, agent_id: str) -> AgentDefinition:
        normalized_id = self._normalize_id(agent_id, "agent_id")
        record = self._latest_accepted_record(db, normalized_id)
        if record is None:
            raise OptimizationError("agent_not_found", "Accepted agent definition was not found.", 404)
        return AgentDefinition.model_validate_json(record.definition_json)
