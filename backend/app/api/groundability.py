import logging

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from app.core.database import get_db
from app.schemas.groundability import GroundabilityEvaluationResponse
from app.services.document_intelligence import DocumentIntelligenceService, get_document_service
from app.services.groundability import GroundabilityEvaluationError, GroundabilityService
from app.services.llm_provider import LLMProvider, get_llm_provider
from app.services.tool_registry import (
    IntegrationRegistry,
    ToolRegistry,
    get_integration_registry,
    get_tool_registry,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/intake/sessions", tags=["groundability"])


def get_groundability_service(
    document_service: DocumentIntelligenceService = Depends(get_document_service),
    llm_provider: LLMProvider = Depends(get_llm_provider),
    tool_registry: ToolRegistry = Depends(get_tool_registry),
    integration_registry: IntegrationRegistry = Depends(get_integration_registry),
) -> GroundabilityService:
    return GroundabilityService(
        document_service,
        llm_provider,
        tool_registry,
        integration_registry,
    )


def _raise_groundability_error(error: GroundabilityEvaluationError) -> HTTPException:
    return HTTPException(
        status_code=error.status_code,
        detail={"code": error.code, "message": str(error)},
    )


@router.post("/{session_id}/groundability", response_model=GroundabilityEvaluationResponse)
async def evaluate_groundability(
    session_id: str,
    db: Session = Depends(get_db),
    service: GroundabilityService = Depends(get_groundability_service),
) -> GroundabilityEvaluationResponse:
    try:
        return await run_in_threadpool(service.evaluate, db, session_id)
    except GroundabilityEvaluationError as exc:
        raise _raise_groundability_error(exc) from exc


@router.get("/{session_id}/groundability", response_model=GroundabilityEvaluationResponse)
async def get_groundability(
    session_id: str,
    db: Session = Depends(get_db),
    service: GroundabilityService = Depends(get_groundability_service),
) -> GroundabilityEvaluationResponse:
    try:
        return await run_in_threadpool(service.get, db, session_id)
    except GroundabilityEvaluationError as exc:
        raise _raise_groundability_error(exc) from exc
