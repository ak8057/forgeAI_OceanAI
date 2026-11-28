import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.api.documents import router as documents_router
from app.api.agents import router as agents_router
from app.api.groundability import router as groundability_router
from app.api.intake import router as intake_router
from app.api.llm import router as llm_router
from app.api.routes import router
from app.core.config import get_settings
from app.core.database import Base, engine
from app.core.logging import configure_logging
from app.models import AgentDefinitionRecord, DocumentRecord, GroundabilityEvaluation, IntakeSession, KnowledgeBase
from app.services.document_errors import DocumentProcessingError

settings = get_settings()
configure_logging(settings.log_level)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_: FastAPI):
    Base.metadata.create_all(bind=engine)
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
