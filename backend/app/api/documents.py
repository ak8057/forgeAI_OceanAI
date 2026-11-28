import hashlib

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from app.core.database import get_db
from app.models.documents import DocumentRecord
from app.schemas.documents import (
    DeleteDocumentResponse,
    DocumentResponse,
    ErrorResponse,
    KnowledgeBaseResponse,
    SearchRequest,
    SearchResponse,
    UploadResponse,
)
from app.schemas.intake import KnowledgeBaseListItem
from app.services.document_errors import DocumentProcessingError
from app.services.document_intelligence import DocumentIntelligenceService, get_document_service

router = APIRouter(prefix="/documents", tags=["documents"])


def _http_error(error: DocumentProcessingError) -> HTTPException:
    if error.code == "invalid_knowledge_base" or error.code == "document_not_found":
        status_code = 404
    elif error.code in {
        "invalid_document",
        "unsupported_file_type",
        "empty_document",
        "document_parse_error",
        "empty_query",
    }:
        status_code = 422
    elif error.code in {"embedding_error", "vector_store_error"}:
        status_code = 503
    else:
        status_code = 500
    return HTTPException(
        status_code=status_code,
        detail={"code": error.code, "message": str(error)},
    )


def _document_response(document: DocumentRecord, duplicate: bool = False) -> DocumentResponse:
    return DocumentResponse.model_validate(document).model_copy(update={"duplicate": duplicate})


@router.post(
    "/upload",
    response_model=UploadResponse,
    status_code=201,
    responses={422: {"model": ErrorResponse}, 404: {"model": ErrorResponse}},
)
async def upload_documents(
    files: list[UploadFile] = File(...),
    knowledge_base_id: str | None = Form(default=None),
    knowledge_base_name: str | None = Form(default=None),
    db: Session = Depends(get_db),
    service: DocumentIntelligenceService = Depends(get_document_service),
) -> UploadResponse:
    try:
        resolved_knowledge_base_id = await run_in_threadpool(
            service.ensure_knowledge_base,
            db,
            knowledge_base_id,
            knowledge_base_name,
        )
    except DocumentProcessingError as exc:
        raise _http_error(exc) from exc

    documents: list[DocumentResponse] = []
    max_size = service.settings.max_upload_size_bytes
    for uploaded_file in files:
        digest = hashlib.sha256()
        content_parts = []
        total_size = 0
        oversized = False
        while chunk := await uploaded_file.read(1024 * 1024):
            digest.update(chunk)
            total_size += len(chunk)
            if not oversized:
                content_parts.append(chunk)
                if total_size > max_size:
                    oversized = True
                    content_parts.clear()

        filename = uploaded_file.filename or ""
        if oversized:
            document, duplicate = await run_in_threadpool(
                service.record_failed_upload,
                db,
                resolved_knowledge_base_id,
                filename,
                digest.hexdigest(),
                "File exceeds the configured upload size limit.",
            )
        else:
            content = b"".join(content_parts)
            document, duplicate = await run_in_threadpool(
                service.ingest_document,
                db,
                resolved_knowledge_base_id,
                filename,
                content,
            )
        documents.append(_document_response(document, duplicate))

    succeeded_count = sum(document.processing_status == "completed" for document in documents)
    return UploadResponse(
        knowledge_base_id=resolved_knowledge_base_id,
        documents=documents,
        succeeded_count=succeeded_count,
        failed_count=len(documents) - succeeded_count,
    )


@router.get(
    "/knowledge-bases/{knowledge_base_id}",
    response_model=KnowledgeBaseResponse,
    responses={404: {"model": ErrorResponse}},
)
async def get_knowledge_base(
    knowledge_base_id: str,
    db: Session = Depends(get_db),
    service: DocumentIntelligenceService = Depends(get_document_service),
) -> KnowledgeBaseResponse:
    try:
        return await run_in_threadpool(service.get_knowledge_base, db, knowledge_base_id)
    except DocumentProcessingError as exc:
        raise _http_error(exc) from exc


@router.post(
    "/knowledge-bases/{knowledge_base_id}/search",
    response_model=SearchResponse,
    responses={404: {"model": ErrorResponse}, 422: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
)
async def search_knowledge_base(
    knowledge_base_id: str,
    request: SearchRequest,
    db: Session = Depends(get_db),
    service: DocumentIntelligenceService = Depends(get_document_service),
) -> SearchResponse:
    try:
        results = await run_in_threadpool(
            service.search,
            db,
            knowledge_base_id,
            request.query,
            request.top_k,
            request.document_ids,
        )
    except DocumentProcessingError as exc:
        raise _http_error(exc) from exc
    return SearchResponse(knowledge_base_id=knowledge_base_id, query=request.query, results=results)


@router.get("/knowledge-bases", response_model=list[KnowledgeBaseListItem])
async def list_knowledge_bases(
    db: Session = Depends(get_db),
    service: DocumentIntelligenceService = Depends(get_document_service),
) -> list[KnowledgeBaseListItem]:
    return await run_in_threadpool(service.list_knowledge_bases, db)


@router.get(
    "/{document_id}",
    response_model=DocumentResponse,
    responses={404: {"model": ErrorResponse}},
)
async def get_document(
    document_id: str,
    db: Session = Depends(get_db),
    service: DocumentIntelligenceService = Depends(get_document_service),
) -> DocumentResponse:
    try:
        document = await run_in_threadpool(service.get_document, db, document_id)
    except DocumentProcessingError as exc:
        raise _http_error(exc) from exc
    return _document_response(document)


@router.delete(
    "/{document_id}",
    response_model=DeleteDocumentResponse,
    responses={404: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
)
async def delete_document(
    document_id: str,
    db: Session = Depends(get_db),
    service: DocumentIntelligenceService = Depends(get_document_service),
) -> DeleteDocumentResponse:
    try:
        await run_in_threadpool(service.delete_document, db, document_id)
    except DocumentProcessingError as exc:
        raise _http_error(exc) from exc
    return DeleteDocumentResponse(document_id=document_id, deleted=True)
