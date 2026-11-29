import logging

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from app.core.config import Settings, get_settings
from app.core.database import get_db
from app.schemas.judge import (
    EvaluationCaseResult,
    EvaluationRunResponse,
    EvaluationRunSummary,
    EvaluationScorecard,
)
from app.services.document_errors import DocumentProcessingError
from app.services.document_intelligence import DocumentIntelligenceService, get_document_service
from app.services.evaluation_judge import EvaluationJudgeService, EvaluationRunError
from app.services.llm_errors import LLMError
from app.services.llm_provider import LLMProvider, get_llm_provider

logger = logging.getLogger(__name__)
router = APIRouter(tags=["evaluation-runs"])


def get_evaluation_judge_service(
    settings: Settings = Depends(get_settings),
    llm_provider: LLMProvider = Depends(get_llm_provider),
    document_service: DocumentIntelligenceService = Depends(get_document_service),
) -> EvaluationJudgeService:
    return EvaluationJudgeService(settings, llm_provider, document_service)


def _raise_judge_error(error: Exception) -> HTTPException:
    if isinstance(error, EvaluationRunError):
        detail = {"code": error.code, "message": str(error)}
        if error.evaluation_run_id:
            detail["evaluation_run_id"] = error.evaluation_run_id
        return HTTPException(
            status_code=error.status_code,
            detail=detail,
        )
    if isinstance(error, LLMError):
        status_code = 503 if error.code in {
            "llm_not_configured",
            "llm_rate_limited",
            "llm_provider_error",
        } else 502
        return HTTPException(
            status_code=status_code,
            detail={"code": error.code, "message": str(error)},
        )
    if isinstance(error, DocumentProcessingError):
        status_code = 404 if error.code in {"invalid_knowledge_base", "document_not_found"} else 503
        return HTTPException(
            status_code=status_code,
            detail={"code": error.code, "message": str(error)},
        )
    logger.exception("Unexpected evaluation judge API error", extra={"error_type": type(error).__name__})
    return HTTPException(
        status_code=500,
        detail={"code": "evaluation_run_error", "message": "The evaluation run could not be processed."},
    )


@router.post(
    "/evaluation-sets/{evaluation_set_id}/runs",
    response_model=EvaluationRunResponse,
    status_code=201,
)
async def start_evaluation_run(
    evaluation_set_id: str,
    db: Session = Depends(get_db),
    service: EvaluationJudgeService = Depends(get_evaluation_judge_service),
) -> EvaluationRunResponse:
    try:
        return await run_in_threadpool(service.run, db, evaluation_set_id)
    except Exception as exc:
        raise _raise_judge_error(exc) from exc


@router.get(
    "/evaluation-runs/{evaluation_run_id}",
    response_model=EvaluationRunResponse,
)
async def get_evaluation_run(
    evaluation_run_id: str,
    db: Session = Depends(get_db),
    service: EvaluationJudgeService = Depends(get_evaluation_judge_service),
) -> EvaluationRunResponse:
    try:
        return await run_in_threadpool(service.get, db, evaluation_run_id)
    except Exception as exc:
        raise _raise_judge_error(exc) from exc


@router.get(
    "/evaluation-runs/{evaluation_run_id}/cases",
    response_model=list[EvaluationCaseResult],
)
async def get_evaluation_run_cases(
    evaluation_run_id: str,
    db: Session = Depends(get_db),
    service: EvaluationJudgeService = Depends(get_evaluation_judge_service),
) -> list[EvaluationCaseResult]:
    try:
        return await run_in_threadpool(service.get_cases, db, evaluation_run_id)
    except Exception as exc:
        raise _raise_judge_error(exc) from exc


@router.get(
    "/evaluation-runs/{evaluation_run_id}/scorecard",
    response_model=EvaluationScorecard,
)
async def get_evaluation_scorecard(
    evaluation_run_id: str,
    db: Session = Depends(get_db),
    service: EvaluationJudgeService = Depends(get_evaluation_judge_service),
) -> EvaluationScorecard:
    try:
        return await run_in_threadpool(service.get_scorecard, db, evaluation_run_id)
    except Exception as exc:
        raise _raise_judge_error(exc) from exc


@router.get(
    "/agents/{agent_id}/evaluation-runs",
    response_model=list[EvaluationRunSummary],
)
async def list_agent_evaluation_runs(
    agent_id: str,
    db: Session = Depends(get_db),
    service: EvaluationJudgeService = Depends(get_evaluation_judge_service),
) -> list[EvaluationRunSummary]:
    try:
        return await run_in_threadpool(service.list_for_agent, db, agent_id)
    except Exception as exc:
        raise _raise_judge_error(exc) from exc
