from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class DocumentResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    document_id: str
    knowledge_base_id: str
    document_name: str
    file_hash: str
    file_type: str
    processing_status: str
    chunk_count: int
    error_code: str | None
    error_message: str | None
    created_at: datetime
    updated_at: datetime
    duplicate: bool = False


class UploadResponse(BaseModel):
    knowledge_base_id: str
    documents: list[DocumentResponse]
    succeeded_count: int
    failed_count: int


class KnowledgeBaseResponse(BaseModel):
    knowledge_base_id: str
    name: str
    created_at: datetime
    document_count: int
    chunk_count: int
    documents: list[DocumentResponse]


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    top_k: int = Field(default=5, ge=1, le=50)
    document_ids: list[str] | None = None


class SearchResult(BaseModel):
    chunk_id: str
    document_id: str
    document_name: str
    text: str
    source_type: str
    page_number: int | None = None
    row_number: int | None = None
    paragraph_index: int | None = None
    distance: float


class SearchResponse(BaseModel):
    knowledge_base_id: str
    query: str
    results: list[SearchResult]


class DeleteDocumentResponse(BaseModel):
    document_id: str
    deleted: bool


class ErrorDetail(BaseModel):
    code: str
    message: str


class ErrorResponse(BaseModel):
    error: ErrorDetail
