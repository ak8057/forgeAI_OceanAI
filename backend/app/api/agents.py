import logging

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from app.core.config import Settings, get_settings
from app.core.database import get_db
from app.schemas.agents import (
    AgentDefinition,
    AgentDefinitionUpdateRequest,
    AgentGenerationRequest,
)
from app.services.agent_generator import AgentGenerationError, AgentGeneratorService
from app.services.llm_errors import LLMError
from app.services.llm_provider import LLMProvider, get_llm_provider
from app.services.tool_registry import (
    IntegrationRegistry,
    ToolRegistry,
    get_integration_registry,
    get_tool_registry,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/agents", tags=["agents"])


def get_agent_generator_service(
    settings: Settings = Depends(get_settings),
    llm_provider: LLMProvider = Depends(get_llm_provider),
    tool_registry: ToolRegistry = Depends(get_tool_registry),
    integration_registry: IntegrationRegistry = Depends(get_integration_registry),
) -> AgentGeneratorService:
    return AgentGeneratorService(settings, llm_provider, tool_registry, integration_registry)


def _raise_agent_error(error: Exception) -> HTTPException:
    if isinstance(error, AgentGenerationError):
        return HTTPException(
            status_code=error.status_code,
            detail={"code": error.code, "message": str(error)},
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
    logger.exception("Unexpected agent definition error", extra={"error_type": type(error).__name__})
    return HTTPException(
        status_code=500,
        detail={"code": "agent_generation_error", "message": "Agent definition could not be processed."},
    )


@router.post("", response_model=AgentDefinition, status_code=201)
async def generate_agent(
    request: AgentGenerationRequest,
    db: Session = Depends(get_db),
    service: AgentGeneratorService = Depends(get_agent_generator_service),
) -> AgentDefinition:
    try:
        return await run_in_threadpool(service.generate, db, request.source_session_id)
    except Exception as exc:
        raise _raise_agent_error(exc) from exc


@router.get("", response_model=list[AgentDefinition])
async def list_agents(
    source_session_id: str | None = Query(default=None, min_length=36, max_length=36),
    db: Session = Depends(get_db),
    service: AgentGeneratorService = Depends(get_agent_generator_service),
) -> list[AgentDefinition]:
    try:
        return await run_in_threadpool(service.list, db, source_session_id)
    except Exception as exc:
        raise _raise_agent_error(exc) from exc


@router.get("/{agent_id}", response_model=AgentDefinition)
async def get_agent(
    agent_id: str,
    db: Session = Depends(get_db),
    service: AgentGeneratorService = Depends(get_agent_generator_service),
) -> AgentDefinition:
    try:
        return await run_in_threadpool(service.get, db, agent_id)
    except Exception as exc:
        raise _raise_agent_error(exc) from exc


@router.patch("/{agent_id}", response_model=AgentDefinition)
async def update_agent(
    agent_id: str,
    request: AgentDefinitionUpdateRequest,
    db: Session = Depends(get_db),
    service: AgentGeneratorService = Depends(get_agent_generator_service),
) -> AgentDefinition:
    try:
        return await run_in_threadpool(
            service.update_retrieval_config,
            db,
            agent_id,
            request.retrieval_config,
        )
    except Exception as exc:
        raise _raise_agent_error(exc) from exc


@router.post("/{agent_id}/approve", response_model=AgentDefinition)
async def approve_agent(
    agent_id: str,
    db: Session = Depends(get_db),
    service: AgentGeneratorService = Depends(get_agent_generator_service),
) -> AgentDefinition:
    try:
        return await run_in_threadpool(service.approve, db, agent_id)
    except Exception as exc:
        raise _raise_agent_error(exc) from exc
