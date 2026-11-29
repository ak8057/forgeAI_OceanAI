import logging

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from app.core.config import Settings, get_settings
from app.core.database import get_db
from app.schemas.evaluations import (
    EvaluationSetResponse,
    EvaluationSetSummary,
    EvaluationTestCase,
)
from app.services.document_errors import DocumentProcessingError
from app.services.document_intelligence import DocumentIntelligenceService, get_document_service
from app.services.evaluation_generator import (
    EvaluationGeneratorService,
    EvaluationSetGenerationError,
)
from app.services.llm_errors import LLMError
from app.services.llm_provider import LLMProvider, get_llm_provider

logger = logging.getLogger(__name__)
router = APIRouter(tags=["evaluations"])


def get_evaluation_generator_service(
    settings: Settings = Depends(get_settings),
    llm_provider: LLMProvider = Depends(get_llm_provider),
    document_service: DocumentIntelligenceService = Depends(get_document_service),
) -> EvaluationGeneratorService:
    return EvaluationGeneratorService(settings, llm_provider, document_service)


def _raise_evaluation_error(error: Exception) -> HTTPException:
    if isinstance(error, EvaluationSetGenerationError):
        detail = {"code": error.code, "message": str(error)}
        if error.evaluation_set_id:
            detail["evaluation_set_id"] = error.evaluation_set_id
        return HTTPException(status_code=error.status_code, detail=detail)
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
    logger.exception("Unexpected evaluation-set API error", extra={"error_type": type(error).__name__})
    return HTTPException(
        status_code=500,
        detail={"code": "evaluation_generation_error", "message": "Evaluation set could not be processed."},
    )


@router.post(
    "/agents/{agent_id}/evaluation-sets",
    response_model=EvaluationSetResponse,
    status_code=201,
)
async def generate_evaluation_set(
    agent_id: str,
    db: Session = Depends(get_db),
    service: EvaluationGeneratorService = Depends(get_evaluation_generator_service),
) -> EvaluationSetResponse:
    try:
        return await run_in_threadpool(service.generate, db, agent_id)
    except Exception as exc:
        raise _raise_evaluation_error(exc) from exc


@router.get(
    "/agents/{agent_id}/evaluation-sets",
    response_model=list[EvaluationSetSummary],
)
async def list_agent_evaluation_sets(
    agent_id: str,
    db: Session = Depends(get_db),
    service: EvaluationGeneratorService = Depends(get_evaluation_generator_service),
) -> list[EvaluationSetSummary]:
    try:
        return await run_in_threadpool(service.list, db, agent_id)
    except Exception as exc:
        raise _raise_evaluation_error(exc) from exc


@router.get("/evaluation-sets", response_model=list[EvaluationSetSummary])
async def list_evaluation_sets(
    agent_id: str | None = Query(default=None, min_length=36, max_length=36),
    db: Session = Depends(get_db),
    service: EvaluationGeneratorService = Depends(get_evaluation_generator_service),
) -> list[EvaluationSetSummary]:
    try:
        return await run_in_threadpool(service.list, db, agent_id)
    except Exception as exc:
        raise _raise_evaluation_error(exc) from exc


@router.get(
    "/evaluation-sets/{evaluation_set_id}",
    response_model=EvaluationSetResponse,
)
async def get_evaluation_set(
    evaluation_set_id: str,
    db: Session = Depends(get_db),
    service: EvaluationGeneratorService = Depends(get_evaluation_generator_service),
) -> EvaluationSetResponse:
    try:
        return await run_in_threadpool(service.get, db, evaluation_set_id)
    except Exception as exc:
        raise _raise_evaluation_error(exc) from exc


@router.get(
    "/evaluation-sets/{evaluation_set_id}/cases/{test_case_id}",
    response_model=EvaluationTestCase,
)
async def get_evaluation_test_case(
    evaluation_set_id: str,
    test_case_id: str,
    db: Session = Depends(get_db),
    service: EvaluationGeneratorService = Depends(get_evaluation_generator_service),
) -> EvaluationTestCase:
    try:
        return await run_in_threadpool(service.get_case, db, evaluation_set_id, test_case_id)
    except Exception as exc:
        raise _raise_evaluation_error(exc) from exc
