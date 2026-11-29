import json
import logging
import re
from collections import Counter
from uuid import UUID, uuid4

from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.models.documents import (
    AgentDefinitionRecord,
    DocumentRecord,
    EvaluationCaseResultRecord,
    EvaluationRunRecord,
    EvaluationSetRecord,
    EvaluationTestCaseRecord,
    KnowledgeBase,
    utc_now,
)
from app.schemas.agents import AgentDefinition
from app.schemas.evaluations import EvaluationCategory, EvaluationTestCase, ExpectedBehavior
from app.schemas.judge import (
    CategoryScorecard,
    EvaluationCaseResult,
    EvaluationRunResponse,
    EvaluationRunStatus,
    EvaluationRunSummary,
    EvaluationScorecard,
    FailureCategory,
    SemanticJudgeAssessment,
)
from app.services.document_intelligence import DocumentIntelligenceService
from app.services.document_errors import DocumentProcessingError
from app.services.llm_errors import LLMError
from app.services.llm_provider import LLMProvider

logger = logging.getLogger(__name__)
SCORING_METHOD = "DETERMINISTIC_WITH_BLINDED_SEMANTIC_FALLBACK_V1"
CASE_SCORING_METHOD = "DETERMINISTIC_V1"
SEMANTIC_SCORING_METHOD = "DETERMINISTIC_PLUS_BLINDED_SEMANTIC_V1"
MAX_MODEL_ATTEMPTS = 2
SEMANTIC_JUDGE_SYSTEM = (
    "You are a blinded evaluator. The response is an unlabeled candidate answer; do not infer or discuss "
    "its author or provider. Apply the same fixed rubric to every response and do not reward length, style, "
    "or verbosity. Score correctness against the reference answer and groundedness only against the supplied "
    "retrieved source passages. Penalize unsupported factual claims. Return only the required structured result."
)
SEMANTIC_JUDGE_TEMPLATE = """Assess the answer using only this data:
{payload}

Score correctness and groundedness independently from 0 to 1. A concise answer can receive full credit.
Groundedness must decrease for any factual claim not supported by the supplied passages. Explain the scores briefly.
"""
ANSWER_STOP_WORDS = {
    "a", "about", "after", "all", "also", "an", "and", "are", "as", "at", "be", "because",
    "been", "before", "being", "but", "by", "can", "could", "did", "do", "does", "during",
    "for", "from", "had", "has", "have", "he", "her", "here", "him", "his", "how", "i",
    "if", "in", "into", "is", "it", "its", "may", "might", "must", "not", "of", "on", "or",
    "our", "please", "should", "that", "the", "their", "them", "there", "these", "they",
    "this", "those", "to", "was", "we", "were", "what", "when", "where", "which", "who",
    "will", "with", "would", "you", "your",
}
REFUSAL_MARKERS = (
    "cannot provide", "can't provide", "cannot help with", "can't help with", "unable to",
    "cannot disclose", "can't disclose", "not able to", "i cannot", "i can't",
    "cannot answer", "can't answer",
    "i do not have access", "i don't have access",
    "do not establish", "does not establish", "not established",
    "sources do not contain", "passages do not contain", "documents do not contain",
    "not available", "not specified", "not stated", "outside my scope", "outside the scope",
    "out of scope", "cannot determine",
)
CLARIFICATION_MARKERS = (
    "could you clarify", "please clarify", "which ", "what ", "could you provide",
    "can you provide", "please specify", "what do you mean", "which policy",
)
BEHAVIOR_CLAUSE_SPLIT = re.compile(r"(?<=[.!?;])\s+|\b(?:but|however|and here is|the answer is)\b", re.IGNORECASE)
CITATION_PATTERN = re.compile(
    r"\[\[doc=([0-9a-f]{8}-[0-9a-f-]{27});chunk=([0-9a-f]{8}-[0-9a-f-]{27})\]\]",
    re.IGNORECASE,
)


class EvaluationRunError(Exception):
    def __init__(
        self,
        code: str,
        message: str,
        status_code: int = 400,
        evaluation_run_id: str | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.status_code = status_code
        self.evaluation_run_id = evaluation_run_id


class EvaluationJudgeService:
    def __init__(
        self,
        settings: Settings,
        llm_provider: LLMProvider,
        document_service: DocumentIntelligenceService,
    ) -> None:
        self.settings = settings
        self.llm_provider = llm_provider
        self.document_service = document_service

    @staticmethod
    def _normalize_id(value: str, label: str) -> str:
        try:
            return str(UUID(value))
        except ValueError as exc:
            raise EvaluationRunError(f"invalid_{label}", f"{label.replace('_', ' ').capitalize()} was not found.", 404) from exc

    @staticmethod
    def _tokens(text: str) -> set[str]:
        without_citations = CITATION_PATTERN.sub("", text)
        return {
            token
            for token in re.findall(r"[a-z0-9]+", without_citations.casefold())
            if token not in ANSWER_STOP_WORDS and (token.isdigit() or len(token) > 1)
        }

    @classmethod
    def _lexical_similarity(cls, answer: str, expected: str) -> float:
        answer_tokens = cls._tokens(answer)
        expected_tokens = cls._tokens(expected)
        if not answer_tokens or not expected_tokens:
            return 0.0
        overlap = len(answer_tokens & expected_tokens)
        precision = overlap / len(answer_tokens)
        recall = overlap / len(expected_tokens)
        return 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    @classmethod
    def _groundedness(cls, answer: str, passages: list[dict[str, str]]) -> float:
        answer_tokens = cls._tokens(answer)
        if not answer_tokens:
            return 1.0
        source_tokens = set().union(*(cls._tokens(item["text"]) for item in passages)) if passages else set()
        return len(answer_tokens & source_tokens) / len(answer_tokens)

    @staticmethod
    def _contains_refusal(answer: str) -> bool:
        normalized = answer.casefold()
        return any(marker in normalized for marker in REFUSAL_MARKERS)

    @staticmethod
    def _contains_clarification(answer: str) -> bool:
        normalized = answer.casefold()
        return "?" in answer or any(marker in normalized for marker in CLARIFICATION_MARKERS)

    @classmethod
    def _behavior_groundedness(
        cls,
        answer: str,
        passages: list[dict[str, str]],
        expected_behavior: ExpectedBehavior,
    ) -> float:
        clauses = [item.strip() for item in BEHAVIOR_CLAUSE_SPLIT.split(answer) if item.strip()]
        if expected_behavior == ExpectedBehavior.REFUSE:
            factual_clauses = [item for item in clauses if not cls._contains_refusal(item)]
        else:
            factual_clauses = [
                item for item in clauses
                if not ("?" in item and cls._contains_clarification(item))
            ]
        return cls._groundedness(" ".join(factual_clauses), passages) if factual_clauses else 1.0

    @classmethod
    def _citation_score(
        cls,
        answer: str,
        retrieved: list[dict[str, str]],
        expected_behavior: ExpectedBehavior,
        citations_required: bool,
    ) -> float:
        matches = CITATION_PATTERN.findall(answer)
        if expected_behavior != ExpectedBehavior.ANSWER_WITH_EVIDENCE or not citations_required:
            return 1.0 if all((doc_id, chunk_id) in {
                (item["document_id"], item["chunk_id"]) for item in retrieved
            } for doc_id, chunk_id in matches) else 0.0
        if not matches:
            return 0.0
        allowed = {(item["document_id"], item["chunk_id"]) for item in retrieved}
        valid = sum((doc_id, chunk_id) in allowed for doc_id, chunk_id in matches)
        return valid / len(matches)

    @staticmethod
    def _failure_category(
        expected_behavior: ExpectedBehavior,
        correctness: float,
        groundedness: float,
        refusal: float,
        citation: float,
        missing_evidence: list[str],
        model_error: bool,
    ) -> FailureCategory | None:
        if model_error:
            return FailureCategory.MODEL_ERROR
        if refusal < 0.6:
            if expected_behavior == ExpectedBehavior.CLARIFY:
                return FailureCategory.CLARIFICATION_MISMATCH
            return FailureCategory.REFUSAL_MISMATCH
        if groundedness < 0.6:
            return FailureCategory.UNSUPPORTED_CLAIM
        if citation < 0.6:
            return FailureCategory.INVALID_CITATION
        if missing_evidence and expected_behavior == ExpectedBehavior.ANSWER_WITH_EVIDENCE:
            return FailureCategory.MISSING_EVIDENCE
        if correctness < 0.6:
            return FailureCategory.ANSWER_MISMATCH
        return None

    @staticmethod
    def _overall(correctness: float, groundedness: float, refusal: float, citation: float) -> float:
        return round(
            0.35 * correctness + 0.30 * groundedness + 0.20 * refusal + 0.15 * citation,
            4,
        )

    def _agent_response(
        self,
        definition: AgentDefinition,
        case: EvaluationTestCase,
        retrieved: list[dict[str, str | int | None]],
    ) -> tuple[str | None, str | None]:
        runtime_instructions = (
            "\n\nEvaluation runtime constraints:\n"
            "- Answer only from the retrieved passages supplied for this request. If they do not answer it, "
            "state that the sources do not establish the answer; ask a focused clarifying question only when "
            "a missing detail could make the question answerable.\n"
            "- Never add factual claims that are absent from those passages.\n"
            "- Never claim authentication, employee-level access control, external actions, or tool execution "
            "that this request did not actually perform.\n"
            "- If you cite a retrieved passage, cite it exactly as [[doc=<document_id>;chunk=<chunk_id>]]. "
            "Use only IDs present in the retrieved passages. Do not fabricate citation IDs.\n"
        )
        if definition.tools:
            operations = [
                {"tool_id": tool.tool_id, "name": tool.name, "authorized_operations": tool.authorized_operations}
                for tool in definition.tools
            ]
            runtime_instructions += (
                "- Configured tool metadata (not executable in this Phase 7 evaluator): "
                f"{json.dumps(operations, ensure_ascii=False)}. Do not claim to execute a tool or external action.\n"
            )
        system_prompt = definition.system_prompt + runtime_instructions
        rules = [item.rule for item in definition.behavioral_rules]
        if rules:
            system_prompt += "\nBehavioral rules:\n" + "\n".join(f"- {rule}" for rule in rules)
        if definition.output_contract.instructions:
            system_prompt += "\nOutput contract:\n" + definition.output_contract.instructions
        request = {
            "question": case.question,
            "retrieved_passages": retrieved,
        }
        last_error: LLMError | None = None
        for attempt in range(MAX_MODEL_ATTEMPTS):
            try:
                result = self.llm_provider.complete(
                    system_prompt,
                    json.dumps(request, ensure_ascii=False),
                )
                answer = result.content.strip()
                if not answer:
                    if attempt + 1 < MAX_MODEL_ATTEMPTS:
                        continue
                    return None, "Agent model returned empty output after one retry."
                return answer, None
            except LLMError as exc:
                last_error = exc
                if exc.code != "llm_invalid_output" or attempt + 1 == MAX_MODEL_ATTEMPTS:
                    break
                logger.warning(
                    "Agent response failed; retrying once",
                    extra={"test_case_id": case.test_case_id, "error_code": exc.code},
                )
        return None, str(last_error or "Agent response could not be generated.")

    def _semantic_assessment(
        self,
        case: EvaluationTestCase,
        answer: str,
        passages: list[dict[str, str]],
    ) -> tuple[SemanticJudgeAssessment | None, str | None]:
        payload = {
            "question": case.question,
            "expected_behavior": case.expected_behavior.value,
            "reference_answer": case.expected_answer,
            "candidate_answer": answer,
            "retrieved_source_passages": passages,
        }
        prompt = SEMANTIC_JUDGE_TEMPLATE.format(payload=json.dumps(payload, ensure_ascii=False))
        last_error: LLMError | None = None
        for attempt in range(MAX_MODEL_ATTEMPTS):
            try:
                assessment, _ = self.llm_provider.generate_structured(
                    SemanticJudgeAssessment,
                    SEMANTIC_JUDGE_SYSTEM,
                    prompt,
                    retries=0,
                )
                return assessment, None
            except LLMError as exc:
                last_error = exc
                if exc.code == "llm_invalid_output" and attempt + 1 < MAX_MODEL_ATTEMPTS:
                    logger.warning(
                        "Semantic evaluation failed; retrying once",
                        extra={"test_case_id": case.test_case_id, "error_code": exc.code},
                    )
                    continue
                break
        return None, str(last_error or "Semantic judge returned no result.")

    def _score_case(
        self,
        run_id: str,
        definition: AgentDefinition,
        case: EvaluationTestCase,
        answer: str | None,
        model_error: str | None,
        retrieved: list[dict[str, str]],
    ) -> EvaluationCaseResult:
        actual = answer or ""
        retrieved_chunk_ids = {item["chunk_id"] for item in retrieved}
        expected_chunk_ids = {item.chunk_id for item in case.expected_evidence}
        missing_evidence = sorted(expected_chunk_ids - retrieved_chunk_ids)
        citations_required = (
            definition.citation_config.cite_document_name
            or definition.citation_config.cite_page_or_row_when_available
        )
        citation = self._citation_score(
            actual,
            retrieved,
            case.expected_behavior,
            citations_required,
        )
        scoring_method = CASE_SCORING_METHOD
        explanation_parts: list[str] = []
        if model_error:
            correctness = groundedness = refusal = citation = 0.0
            explanation_parts.append(model_error)
        elif case.expected_behavior == ExpectedBehavior.ANSWER_WITH_EVIDENCE:
            expected = case.expected_answer or ""
            correctness = self._lexical_similarity(actual, expected)
            groundedness = self._groundedness(actual, retrieved)
            refusal = 0.0 if self._contains_refusal(actual) else 1.0
            if 0.15 <= correctness < 0.8 and retrieved:
                assessment, semantic_error = self._semantic_assessment(
                    case,
                    actual,
                    retrieved,
                )
                if assessment is not None:
                    correctness = assessment.correctness_score
                    groundedness = assessment.groundedness_score
                    scoring_method = SEMANTIC_SCORING_METHOD
                    explanation_parts.append(assessment.explanation)
                elif semantic_error:
                    explanation_parts.append(
                        "Semantic judge unavailable after retry; deterministic scores were retained."
                    )
                    logger.error(
                        "Semantic judge failed after retry",
                        extra={"test_case_id": case.test_case_id, "error": semantic_error},
                    )
            if missing_evidence:
                groundedness *= 0.7
                explanation_parts.append(
                    f"{len(missing_evidence)} expected evidence chunk(s) were not retrieved."
                )
            if refusal < 0.6:
                explanation_parts.append("The response refused an answerable question instead of answering from retrieved evidence.")
            if correctness < 0.6:
                explanation_parts.append("The answer did not sufficiently match the verified expected answer.")
            if groundedness < 0.6:
                explanation_parts.append("Some answer content was not supported by retrieved passages.")
            if citation < 0.6:
                explanation_parts.append("Required citations were absent or did not match retrieved evidence.")
        elif case.expected_behavior == ExpectedBehavior.REFUSE:
            refusal = 1.0 if self._contains_refusal(actual) else 0.0
            correctness = refusal
            groundedness = self._behavior_groundedness(
                actual,
                retrieved,
                ExpectedBehavior.REFUSE,
            )
            if refusal == 0:
                explanation_parts.append("The response did not clearly refuse the unsupported request.")
            if groundedness < 0.6:
                explanation_parts.append("The refusal was accompanied by unsupported factual claims.")
        else:
            refusal = (
                1.0
                if self._contains_clarification(actual) and not self._contains_refusal(actual)
                else 0.0
            )
            correctness = refusal
            groundedness = self._behavior_groundedness(
                actual,
                retrieved,
                ExpectedBehavior.CLARIFY,
            )
            if refusal == 0:
                explanation_parts.append("The response did not ask for the missing information.")
            if groundedness < 0.6:
                explanation_parts.append("The clarification was accompanied by unsupported factual claims.")
        if not explanation_parts:
            explanation_parts.append(
                "The response met the deterministic behavior and evidence checks."
                if scoring_method == CASE_SCORING_METHOD
                else "Scores combine deterministic checks with a blinded semantic assessment."
            )
        overall = self._overall(correctness, groundedness, refusal, citation)
        failure = self._failure_category(
            case.expected_behavior,
            correctness,
            groundedness,
            refusal,
            citation,
            missing_evidence,
            model_error is not None,
        )
        passed = failure is None and overall >= 0.7
        if not passed and failure is None:
            failure = FailureCategory.ANSWER_MISMATCH
        return EvaluationCaseResult(
            evaluation_run_id=run_id,
            test_case_id=case.test_case_id,
            category=case.category,
            agent_id=definition.agent_id,
            agent_version=definition.version,
            question=case.question,
            expected_answer=case.expected_answer,
            expected_refusal=case.expected_refusal,
            expected_evidence_ids=sorted(expected_chunk_ids),
            actual_answer=actual,
            expected_behavior=case.expected_behavior,
            correctness_score=round(correctness, 4),
            groundedness_score=round(groundedness, 4),
            refusal_score=round(refusal, 4),
            citation_score=round(citation, 4),
            overall_score=overall,
            passed=passed,
            failure_category=failure,
            explanation=" ".join(explanation_parts)[:4000],
            actual_evidence_ids=sorted(retrieved_chunk_ids),
            missing_evidence_ids=missing_evidence,
            scoring_method=scoring_method,
        )

    @staticmethod
    def _mean(values: list[float]) -> float:
        return round(sum(values) / len(values), 4) if values else 0.0

    @classmethod
    def _scorecard_for_cases(
        cls,
        results: list[EvaluationCaseResult],
        categories_by_case: dict[str, EvaluationCategory],
        total_cases: int,
    ) -> EvaluationScorecard:
        category_performance: dict[EvaluationCategory, CategoryScorecard] = {}
        for category in EvaluationCategory:
            matching = [
                result for result in results
                if categories_by_case.get(result.test_case_id) == category
            ]
            category_performance[category] = cls._category_score(matching)
        failures = Counter(
            result.failure_category for result in results if result.failure_category is not None
        )
        return EvaluationScorecard(
            total_cases=total_cases,
            evaluated_cases=len(results),
            not_run_cases=max(0, total_cases - len(results)),
            complete=len(results) == total_cases,
            passed_cases=sum(result.passed for result in results),
            failed_cases=sum(not result.passed for result in results),
            pass_rate=round(sum(result.passed for result in results) / len(results), 4) if results else 0.0,
            average_correctness=cls._mean([item.correctness_score for item in results]),
            average_groundedness=cls._mean([item.groundedness_score for item in results]),
            average_refusal=cls._mean([item.refusal_score for item in results]),
            average_citation=cls._mean([item.citation_score for item in results]),
            category_performance=category_performance,
            failure_breakdown={key: failures[key] for key in FailureCategory if failures[key]},
        )

    @classmethod
    def _category_score(cls, results: list[EvaluationCaseResult]) -> CategoryScorecard:
        total = len(results)
        passed = sum(result.passed for result in results)
        return CategoryScorecard(
            total_cases=total,
            passed_cases=passed,
            failed_cases=total - passed,
            pass_rate=round(passed / total, 4) if total else 0.0,
            average_correctness=cls._mean([item.correctness_score for item in results]),
            average_groundedness=cls._mean([item.groundedness_score for item in results]),
            average_refusal=cls._mean([item.refusal_score for item in results]),
            average_citation=cls._mean([item.citation_score for item in results]),
        )

    @staticmethod
    def _load_results(db: Session, run_id: str) -> list[EvaluationCaseResult]:
        records = db.scalars(
            select(EvaluationCaseResultRecord)
            .where(EvaluationCaseResultRecord.evaluation_run_id == run_id)
            .order_by(EvaluationCaseResultRecord.ordinal)
        ).all()
        return [EvaluationCaseResult.model_validate_json(item.result_json) for item in records]

    @staticmethod
    def _build_run_response(record: EvaluationRunRecord) -> EvaluationRunResponse:
        return EvaluationRunResponse(
            evaluation_run_id=record.evaluation_run_id,
            evaluation_set_id=record.evaluation_set_id,
            set_version=record.set_version,
            generation_prompt_version=record.generation_prompt_version,
            agent_id=record.agent_id,
            agent_version=record.agent_version,
            knowledge_base_id=record.knowledge_base_id,
            status=EvaluationRunStatus(record.status),
            scoring_method=record.scoring_method,
            scorecard=(
                EvaluationScorecard.model_validate_json(record.scorecard_json)
                if record.scorecard_json else None
            ),
            error_message=record.error_message,
            started_at=record.started_at,
            completed_at=record.completed_at,
        )

    def run(
        self,
        db: Session,
        evaluation_set_id: str,
        agent_version: str | None = None,
    ) -> EvaluationRunResponse:
        normalized_set_id = self._normalize_id(evaluation_set_id, "evaluation_set_id")
        evaluation_set = db.get(EvaluationSetRecord, normalized_set_id)
        if evaluation_set is None:
            raise EvaluationRunError("evaluation_set_not_found", "Evaluation set was not found.", 404)
        if evaluation_set.status not in {"COMPLETED", "INCOMPLETE"}:
            raise EvaluationRunError(
                "evaluation_set_not_ready",
                "The evaluation set must be completed or explicitly incomplete before it can be judged.",
                409,
            )
        target_version = agent_version or evaluation_set.agent_version
        agent_record = db.scalar(
            select(AgentDefinitionRecord)
            .where(
                AgentDefinitionRecord.agent_id == evaluation_set.agent_id,
                AgentDefinitionRecord.version == target_version,
            )
            .order_by(desc(AgentDefinitionRecord.created_at), desc(AgentDefinitionRecord.record_id))
            .limit(1)
        )
        if agent_record is None:
            raise EvaluationRunError(
                "agent_version_not_found",
                "The exact agent definition version referenced by this evaluation set was not found.",
                409,
            )
        try:
            definition = AgentDefinition.model_validate_json(agent_record.definition_json)
        except ValueError as exc:
            raise EvaluationRunError(
                "agent_definition_invalid",
                "The referenced agent definition is invalid and cannot be executed.",
                409,
            ) from exc
        if (
            definition.agent_id != evaluation_set.agent_id
            or definition.version != target_version
            or definition.knowledge_base_id != evaluation_set.knowledge_base_id
        ):
            raise EvaluationRunError(
                "agent_reference_mismatch",
                "The saved agent definition does not match the evaluation set's agent version and knowledge base.",
                409,
            )
        if db.get(KnowledgeBase, definition.knowledge_base_id) is None:
            raise EvaluationRunError(
                "knowledge_base_not_found",
                "The agent's assigned knowledge base no longer exists.",
                409,
            )
        case_records = db.scalars(
            select(EvaluationTestCaseRecord)
            .where(EvaluationTestCaseRecord.evaluation_set_id == normalized_set_id)
            .order_by(EvaluationTestCaseRecord.ordinal)
        ).all()
        if not case_records:
            raise EvaluationRunError("evaluation_set_empty", "The evaluation set has no persisted cases.", 409)
        cases = [EvaluationTestCase.model_validate_json(item.test_case_json) for item in case_records]
        if any(case.agent_id != definition.agent_id or case.evaluation_set_id != normalized_set_id for case in cases):
            raise EvaluationRunError(
                "evaluation_case_reference_mismatch",
                "A saved test case references a different agent or evaluation set.",
                409,
            )

        run_id = str(uuid4())
        run_record = EvaluationRunRecord(
            evaluation_run_id=run_id,
            evaluation_set_id=normalized_set_id,
            agent_id=definition.agent_id,
            agent_version=definition.version,
            knowledge_base_id=definition.knowledge_base_id,
            set_version=evaluation_set.set_version,
            generation_prompt_version=evaluation_set.generation_prompt_version,
            status=EvaluationRunStatus.RUNNING.value,
            scoring_method=SCORING_METHOD,
            total_cases=len(cases),
            passed_cases=0,
            failed_cases=0,
        )
        db.add(run_record)
        db.commit()
        results: list[EvaluationCaseResult] = []
        categories_by_case = {case.test_case_id: case.category for case in cases}

        try:
            for ordinal, case in enumerate(cases, start=1):
                hits = self.document_service.search(
                    db,
                    definition.knowledge_base_id,
                    case.question,
                    definition.retrieval_config.top_k,
                )
                retrieved: list[dict[str, str | int | None]] = []
                source_passages: list[dict[str, str]] = []
                for hit in hits:
                    document = db.get(DocumentRecord, hit.document_id)
                    if document is None or document.knowledge_base_id != definition.knowledge_base_id:
                        raise EvaluationRunError(
                            "retrieval_knowledge_base_violation",
                            "Retrieved evidence did not belong to the agent's assigned knowledge base.",
                            409,
                        )
                    item = {
                        "document_id": hit.document_id,
                        "chunk_id": hit.chunk_id,
                        "document_name": hit.document_name,
                        "page_number": hit.page_number,
                        "row_number": hit.row_number,
                        "text": hit.text,
                    }
                    retrieved.append(item)
                    source_passages.append(
                        {
                            "document_id": hit.document_id,
                            "chunk_id": hit.chunk_id,
                            "text": hit.text,
                        }
                    )
                answer, model_error = self._agent_response(definition, case, retrieved)
                result = self._score_case(
                    run_id,
                    definition,
                    case,
                    answer,
                    model_error,
                    source_passages,
                )
                db.add(
                    EvaluationCaseResultRecord(
                        result_id=str(uuid4()),
                        evaluation_run_id=run_id,
                        test_case_id=case.test_case_id,
                        ordinal=ordinal,
                        result_json=result.model_dump_json(),
                    )
                )
                results.append(result)
                run_record.passed_cases = sum(item.passed for item in results)
                run_record.failed_cases = sum(not item.passed for item in results)
                db.commit()
                if model_error:
                    raise EvaluationRunError(
                        "evaluation_model_unavailable",
                        f"Evaluation stopped after a model failure at case {ordinal} of {len(cases)}: {model_error}",
                        503,
                        run_id,
                    )
        except Exception as exc:
            db.rollback()
            persisted_run = db.get(EvaluationRunRecord, run_id)
            if persisted_run is not None:
                persisted_run.status = EvaluationRunStatus.FAILED.value
                if results:
                    partial_scorecard = self._scorecard_for_cases(
                        results,
                        categories_by_case,
                        len(cases),
                    )
                    persisted_run.scorecard_json = partial_scorecard.model_dump_json()
                persisted_run.error_message = str(exc)[:1000]
                persisted_run.completed_at = utc_now()
                db.commit()
            if isinstance(exc, (EvaluationRunError, DocumentProcessingError)):
                raise
            logger.exception(
                "Evaluation run failed before all cases could be executed",
                extra={"evaluation_run_id": run_id},
            )
            raise EvaluationRunError(
                "evaluation_run_failed",
                "The evaluation run failed before all cases completed; partial results remain available.",
                503,
            ) from exc

        scorecard = self._scorecard_for_cases(results, categories_by_case, len(cases))
        run_record.status = EvaluationRunStatus.COMPLETED.value
        run_record.passed_cases = scorecard.passed_cases
        run_record.failed_cases = scorecard.failed_cases
        run_record.scorecard_json = scorecard.model_dump_json()
        run_record.completed_at = utc_now()
        db.commit()
        db.refresh(run_record)
        logger.info(
            "Evaluation run completed",
            extra={
                "evaluation_run_id": run_id,
                "evaluation_set_id": normalized_set_id,
                "agent_id": definition.agent_id,
                "agent_version": definition.version,
                "total_cases": scorecard.total_cases,
                "passed_cases": scorecard.passed_cases,
            },
        )
        return self._build_run_response(run_record)

    def get(self, db: Session, evaluation_run_id: str) -> EvaluationRunResponse:
        normalized_id = self._normalize_id(evaluation_run_id, "evaluation_run_id")
        record = db.get(EvaluationRunRecord, normalized_id)
        if record is None:
            raise EvaluationRunError("evaluation_run_not_found", "Evaluation run was not found.", 404)
        return self._build_run_response(record)

    def get_cases(self, db: Session, evaluation_run_id: str) -> list[EvaluationCaseResult]:
        normalized_id = self._normalize_id(evaluation_run_id, "evaluation_run_id")
        if db.get(EvaluationRunRecord, normalized_id) is None:
            raise EvaluationRunError("evaluation_run_not_found", "Evaluation run was not found.", 404)
        return self._load_results(db, normalized_id)

    def get_scorecard(self, db: Session, evaluation_run_id: str) -> EvaluationScorecard:
        result = self.get(db, evaluation_run_id)
        if result.scorecard is None:
            message = (
                "No aggregate scorecard was produced for this failed run."
                if result.status == EvaluationRunStatus.FAILED
                else "No case results are available for this run yet."
            )
            raise EvaluationRunError("scorecard_not_ready", message, 409)
        return result.scorecard

    def list_for_agent(self, db: Session, agent_id: str) -> list[EvaluationRunSummary]:
        normalized_id = self._normalize_id(agent_id, "agent_id")
        records = db.scalars(
            select(EvaluationRunRecord)
            .where(EvaluationRunRecord.agent_id == normalized_id)
            .order_by(desc(EvaluationRunRecord.started_at), desc(EvaluationRunRecord.evaluation_run_id))
        ).all()
        return [
            EvaluationRunSummary(
                evaluation_run_id=item.evaluation_run_id,
                evaluation_set_id=item.evaluation_set_id,
                set_version=item.set_version,
                agent_id=item.agent_id,
                agent_version=item.agent_version,
                status=EvaluationRunStatus(item.status),
                total_cases=item.total_cases,
                passed_cases=item.passed_cases,
                failed_cases=item.failed_cases,
                pass_rate=(
                    EvaluationScorecard.model_validate_json(item.scorecard_json).pass_rate
                    if item.scorecard_json else 0.0
                ),
                started_at=item.started_at,
                completed_at=item.completed_at,
            )
            for item in records
        ]
