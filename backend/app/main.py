import logging
from contextlib import asynccontextmanager

from sqlalchemy import Engine, inspect, text
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.api.documents import router as documents_router
from app.api.evaluations import router as evaluations_router
from app.api.agents import router as agents_router
from app.api.groundability import router as groundability_router
from app.api.intake import router as intake_router
from app.api.judge import router as judge_router
from app.api.llm import router as llm_router
from app.api.optimization import router as optimization_router
from app.api.routes import router
from app.api.runtime import router as runtime_router
from app.core.config import get_settings
from app.core.database import Base, engine
from app.core.logging import configure_logging
from app.models import (
    AgentDefinitionRecord,
    AgentExecutionRecord,
    DocumentRecord,
    EvaluationSetRecord,
    EvaluationTestCaseRecord,
    EvaluationRunRecord,
    EvaluationCaseResultRecord,
    GroundabilityEvaluation,
    IntakeSession,
    KnowledgeBase,
    OptimizationIterationRecord,
    OptimizationRunRecord,
)
from app.services.document_errors import DocumentProcessingError

settings = get_settings()
configure_logging(settings.log_level)
logger = logging.getLogger(__name__)


def _migrate_evaluation_coverage_columns(database_engine: Engine = engine) -> None:
    columns = {column["name"] for column in inspect(database_engine).get_columns("evaluation_sets")}
    additions = {
        "required_topics_json": "TEXT NOT NULL DEFAULT '[]'",
        "covered_topics_json": "TEXT NOT NULL DEFAULT '[]'",
        "missing_topics_json": "TEXT NOT NULL DEFAULT '[]'",
        "coverage_percentage": "FLOAT NOT NULL DEFAULT 0",
        "validation_status": "VARCHAR(24) NOT NULL DEFAULT 'NOT_EVALUATED'",
    }
    missing = {name: declaration for name, declaration in additions.items() if name not in columns}
    if not missing:
        return
    with database_engine.begin() as connection:
        for name, declaration in missing.items():
            connection.execute(text(f"ALTER TABLE evaluation_sets ADD COLUMN {name} {declaration}"))


def _migrate_agent_definition_accepted_column(database_engine: Engine = engine) -> None:
    columns = {column["name"] for column in inspect(database_engine).get_columns("agent_definition_records")}
    if "is_accepted" in columns:
        return
    with database_engine.begin() as connection:
        connection.execute(text("ALTER TABLE agent_definition_records ADD COLUMN is_accepted BOOLEAN NOT NULL DEFAULT 1"))


@asynccontextmanager
async def lifespan(_: FastAPI):
    Base.metadata.create_all(bind=engine)
    _migrate_evaluation_coverage_columns()
    _migrate_agent_definition_accepted_column()
    logger.info("Starting %s", settings.app_name)
    yield
    logger.info("Stopping %s", settings.app_name)


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(router, prefix=settings.api_prefix)
app.include_router(documents_router, prefix=settings.api_prefix)
app.include_router(intake_router, prefix=settings.api_prefix)
app.include_router(groundability_router, prefix=settings.api_prefix)
app.include_router(agents_router, prefix=settings.api_prefix)
app.include_router(evaluations_router, prefix=settings.api_prefix)
app.include_router(judge_router, prefix=settings.api_prefix)
app.include_router(optimization_router, prefix=settings.api_prefix)
app.include_router(runtime_router, prefix=settings.api_prefix)
app.include_router(llm_router, prefix=settings.api_prefix)


@app.exception_handler(HTTPException)
async def http_exception_handler(_: Request, exc: HTTPException) -> JSONResponse:
    if isinstance(exc.detail, dict):
        error = exc.detail
    else:
        error = {"code": "http_error", "message": str(exc.detail)}
    return JSONResponse(status_code=exc.status_code, content={"error": error}, headers=exc.headers)


@app.exception_handler(RequestValidationError)
async def request_validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    logger.info(
        "API request validation failed",
        extra={
            "path": str(request.url.path),
            "validation_errors": [
                {"location": error.get("loc"), "message": error.get("msg"), "type": error.get("type")}
                for error in exc.errors()
            ]
        },
    )
    return JSONResponse(
        status_code=422,
        content={"error": {"code": "request_validation_error", "message": "The request did not match the API schema."}},
    )


@app.exception_handler(DocumentProcessingError)
async def document_processing_exception_handler(_: Request, exc: DocumentProcessingError) -> JSONResponse:
    if exc.code in {"invalid_knowledge_base", "document_not_found"}:
        status_code = 404
    elif exc.code in {"invalid_document", "unsupported_file_type", "empty_document", "document_parse_error", "empty_query"}:
        status_code = 422
    elif exc.code in {"embedding_error", "vector_store_error"}:
        status_code = 503
    else:
        status_code = 500
    return JSONResponse(
        status_code=status_code,
        content={"error": {"code": exc.code, "message": str(exc)}},
    )
