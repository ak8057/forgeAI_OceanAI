import logging

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from app.core.config import Settings, get_settings
from app.core.database import get_db
from app.schemas.intake import (
    AnswerIntakeRequest,
    FinalizeIntakeRequest,
    IntakeSessionResponse,
    IntakeRequirementsResponse,
    StartIntakeRequest,
)
from app.services.document_intelligence import DocumentIntelligenceService, get_document_service
from app.services.intake_service import IntakeService, IntakeServiceError
from app.services.llm_errors import LLMError
from app.services.llm_provider import LLMProvider, get_llm_provider

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/intake", tags=["intake"])


def get_intake_service(
    settings: Settings = Depends(get_settings),
    llm_provider: LLMProvider = Depends(get_llm_provider),
    document_service: DocumentIntelligenceService = Depends(get_document_service),
) -> IntakeService:
    return IntakeService(settings, llm_provider, document_service)


def _raise_intake_error(error: Exception) -> HTTPException:
    if isinstance(error, IntakeServiceError):
        return HTTPException(
            status_code=error.status_code,
            detail={"code": error.code, "message": str(error)},
        )
    if isinstance(error, LLMError):
        status_code = 503 if error.code in {"llm_not_configured", "llm_rate_limited", "llm_provider_error"} else 502
        return HTTPException(
            status_code=status_code,
            detail={"code": error.code, "message": str(error)},
        )
    logger.exception("Unexpected intake API error", extra={"error_type": type(error).__name__})
    return HTTPException(
        status_code=500,
        detail={"code": "intake_processing_error", "message": "Intake processing could not be completed."},
    )


@router.post("/sessions", response_model=IntakeSessionResponse, status_code=201)
async def start_intake(
    request: StartIntakeRequest,
    db: Session = Depends(get_db),
    service: IntakeService = Depends(get_intake_service),
) -> IntakeSessionResponse:
    try:
        return await run_in_threadpool(service.start, db, request.brief, request.knowledge_base_id)
    except Exception as exc:
        raise _raise_intake_error(exc) from exc


@router.get("/sessions/{session_id}", response_model=IntakeSessionResponse)
async def get_intake_session(
    session_id: str,
    db: Session = Depends(get_db),
    service: IntakeService = Depends(get_intake_service),
) -> IntakeSessionResponse:
    try:
        return await run_in_threadpool(service.get, db, session_id)
    except Exception as exc:
        raise _raise_intake_error(exc) from exc


@router.post("/sessions/{session_id}/answer", response_model=IntakeSessionResponse)
async def answer_intake(
    session_id: str,
    request: AnswerIntakeRequest,
    db: Session = Depends(get_db),
    service: IntakeService = Depends(get_intake_service),
) -> IntakeSessionResponse:
    try:
        return await run_in_threadpool(service.answer, db, session_id, request.answer, request.skip)
    except Exception as exc:
        raise _raise_intake_error(exc) from exc


@router.post("/sessions/{session_id}/finalize", response_model=IntakeSessionResponse)
async def finalize_intake(
    session_id: str,
    request: FinalizeIntakeRequest,
    db: Session = Depends(get_db),
    service: IntakeService = Depends(get_intake_service),
) -> IntakeSessionResponse:
    try:
        return await run_in_threadpool(
            service.finalize,
            db,
            session_id,
            request.requirements_override,
        )
    except Exception as exc:
        raise _raise_intake_error(exc) from exc


@router.get("/sessions/{session_id}/requirements")
async def get_intake_requirements(
    session_id: str,
    db: Session = Depends(get_db),
    service: IntakeService = Depends(get_intake_service),
) -> IntakeRequirementsResponse:
    try:
        return await run_in_threadpool(service.requirements, db, session_id)
    except Exception as exc:
        raise _raise_intake_error(exc) from exc
