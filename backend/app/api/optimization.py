import logging

from fastapi import APIRouter, Body, Depends, HTTPException
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from app.core.config import Settings, get_settings
from app.core.database import get_db
from app.schemas.agents import AgentDefinition
from app.schemas.optimization import (
    OptimizationIterationResponse,
    OptimizationRunResponse,
    OptimizationRunSummary,
    StartOptimizationRequest,
)
from app.services.document_intelligence import DocumentIntelligenceService, get_document_service
from app.services.evaluation_judge import EvaluationJudgeService
from app.services.llm_errors import LLMError
from app.services.llm_provider import LLMProvider, get_llm_provider
from app.services.optimizer import OptimizationError, OptimizationService

logger = logging.getLogger(__name__)
router = APIRouter(tags=["optimization"])


def get_optimization_service(
    settings: Settings = Depends(get_settings),
    llm_provider: LLMProvider = Depends(get_llm_provider),
    document_service: DocumentIntelligenceService = Depends(get_document_service),
) -> OptimizationService:
    judge_service = EvaluationJudgeService(settings, llm_provider, document_service)
    return OptimizationService(settings, llm_provider, judge_service)


def _raise_optimization_error(error: Exception) -> HTTPException:
    if isinstance(error, OptimizationError):
        detail = {"code": error.code, "message": str(error)}
        if error.optimization_run_id:
            detail["optimization_run_id"] = error.optimization_run_id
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
    logger.exception("Unexpected optimization API error", extra={"error_type": type(error).__name__})
    return HTTPException(
        status_code=500,
        detail={"code": "optimization_error", "message": "Optimization could not be processed."},
    )


@router.post(
    "/agents/{agent_id}/optimizations",
    response_model=OptimizationRunResponse,
    status_code=201,
)
async def start_optimization(
    agent_id: str,
    request: StartOptimizationRequest = Body(default_factory=StartOptimizationRequest),
    db: Session = Depends(get_db),
    service: OptimizationService = Depends(get_optimization_service),
) -> OptimizationRunResponse:
    try:
        return await run_in_threadpool(service.run, db, agent_id, request)
    except Exception as exc:
        raise _raise_optimization_error(exc) from exc


@router.get(
    "/agents/{agent_id}/optimizations",
    response_model=list[OptimizationRunSummary],
)
async def list_agent_optimizations(
    agent_id: str,
    db: Session = Depends(get_db),
    service: OptimizationService = Depends(get_optimization_service),
) -> list[OptimizationRunSummary]:
    try:
        return await run_in_threadpool(service.list_for_agent, db, agent_id)
    except Exception as exc:
        raise _raise_optimization_error(exc) from exc


@router.get(
    "/optimizations/{optimization_run_id}",
    response_model=OptimizationRunResponse,
)
async def get_optimization_run(
    optimization_run_id: str,
    db: Session = Depends(get_db),
    service: OptimizationService = Depends(get_optimization_service),
) -> OptimizationRunResponse:
    try:
        return await run_in_threadpool(service.get_run, db, optimization_run_id)
    except Exception as exc:
        raise _raise_optimization_error(exc) from exc


@router.get(
    "/optimizations/{optimization_run_id}/iterations",
    response_model=list[OptimizationIterationResponse],
)
async def list_optimization_iterations(
    optimization_run_id: str,
    db: Session = Depends(get_db),
    service: OptimizationService = Depends(get_optimization_service),
) -> list[OptimizationIterationResponse]:
    try:
        return await run_in_threadpool(service.get_iterations, db, optimization_run_id)
    except Exception as exc:
        raise _raise_optimization_error(exc) from exc


@router.get(
    "/optimizations/{optimization_run_id}/iterations/{iteration_number}",
    response_model=OptimizationIterationResponse,
)
async def get_optimization_iteration(
    optimization_run_id: str,
    iteration_number: int,
    db: Session = Depends(get_db),
    service: OptimizationService = Depends(get_optimization_service),
) -> OptimizationIterationResponse:
    try:
        return await run_in_threadpool(service.get_iteration, db, optimization_run_id, iteration_number)
    except Exception as exc:
        raise _raise_optimization_error(exc) from exc


@router.get(
    "/agents/{agent_id}/accepted",
    response_model=AgentDefinition,
)
async def get_accepted_agent_definition(
    agent_id: str,
    db: Session = Depends(get_db),
    service: OptimizationService = Depends(get_optimization_service),
) -> AgentDefinition:
    try:
        return await run_in_threadpool(service.get_accepted_agent, db, agent_id)
    except Exception as exc:
        raise _raise_optimization_error(exc) from exc
