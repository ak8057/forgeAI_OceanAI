import logging

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from app.core.config import Settings, get_settings
from app.core.database import get_db
from app.schemas.runtime import (
    RuntimeMetadataResponse,
    RuntimeQueryRequest,
    RuntimeQueryResponse,
)
from app.services.agent_runtime import AgentRuntimeError, AgentRuntimeService
from app.services.document_errors import DocumentProcessingError
from app.services.document_intelligence import DocumentIntelligenceService, get_document_service
from app.services.llm_provider import LLMProvider, get_llm_provider
from app.services.tool_registry import (
    IntegrationRegistry,
    ToolRegistry,
    get_integration_registry,
    get_tool_registry,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/runtime", tags=["runtime"])


def get_agent_runtime_service(
    settings: Settings = Depends(get_settings),
    llm_provider: LLMProvider = Depends(get_llm_provider),
    document_service: DocumentIntelligenceService = Depends(get_document_service),
    tool_registry: ToolRegistry = Depends(get_tool_registry),
    integration_registry: IntegrationRegistry = Depends(get_integration_registry),
) -> AgentRuntimeService:
    return AgentRuntimeService(
        settings,
        llm_provider,
        document_service,
        tool_registry,
        integration_registry,
    )


def _raise_runtime_error(error: Exception) -> HTTPException:
    if isinstance(error, AgentRuntimeError):
        detail = {"code": error.code, "message": str(error)}
        if error.execution_id:
            detail["execution_id"] = error.execution_id
        return HTTPException(status_code=error.status_code, detail=detail)
    if isinstance(error, DocumentProcessingError):
        status_code = 404 if error.code in {"invalid_knowledge_base", "document_not_found"} else 503
        return HTTPException(
            status_code=status_code,
            detail={"code": error.code, "message": str(error)},
        )
    logger.exception("Unexpected runtime API error", extra={"error_type": type(error).__name__})
    return HTTPException(
        status_code=500,
        detail={"code": "runtime_error", "message": "Runtime execution failed."},
    )


@router.get("/agents/{agent_id}", response_model=RuntimeMetadataResponse)
async def get_runtime_metadata(
    agent_id: str,
    agent_version: str | None = Query(default=None),
    db: Session = Depends(get_db),
    service: AgentRuntimeService = Depends(get_agent_runtime_service),
) -> RuntimeMetadataResponse:
    try:
        return await run_in_threadpool(service.get_metadata, db, agent_id, agent_version)
    except Exception as exc:
        raise _raise_runtime_error(exc) from exc


@router.post("/agents/{agent_id}/execute", response_model=RuntimeQueryResponse)
async def execute_agent_query(
    agent_id: str,
    request: RuntimeQueryRequest,
    db: Session = Depends(get_db),
    service: AgentRuntimeService = Depends(get_agent_runtime_service),
) -> RuntimeQueryResponse:
    try:
        return await run_in_threadpool(service.execute, db, agent_id, request)
    except Exception as exc:
        raise _raise_runtime_error(exc) from exc


@router.get("/agents/{agent_id}/executions", response_model=list[RuntimeQueryResponse])
async def list_agent_executions(
    agent_id: str,
    db: Session = Depends(get_db),
    service: AgentRuntimeService = Depends(get_agent_runtime_service),
) -> list[RuntimeQueryResponse]:
    try:
        return await run_in_threadpool(service.list_executions, db, agent_id)
    except Exception as exc:
        raise _raise_runtime_error(exc) from exc
