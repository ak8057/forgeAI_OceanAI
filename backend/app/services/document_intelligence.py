import hashlib
import logging
import os
import tempfile
from functools import lru_cache
from pathlib import Path, PurePath
from uuid import UUID, uuid4

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.models.documents import DocumentRecord, KnowledgeBase, utc_now
from app.schemas.documents import KnowledgeBaseResponse, SearchResult
from app.schemas.intake import KnowledgeBaseListItem
from app.services.chunking import chunk_document
from app.services.document_errors import (
    DocumentNotFoundError,
    DocumentProcessingError,
    DocumentValidationError,
    EmptyDocumentError,
    EmptyQueryError,
    EmbeddingError,
    InvalidKnowledgeBaseError,
)
from app.services.embeddings import EmbeddingProvider, get_embedding_provider
from app.services.parsers.common import parse_document, safe_display_name
from app.services.vector_store import ChromaVectorStore

logger = logging.getLogger(__name__)


class DocumentIntelligenceService:
    def __init__(
        self,
        settings: Settings,
        embedding_provider: EmbeddingProvider,
        vector_store: ChromaVectorStore,
    ) -> None:
        self.settings = settings
        self.embedding_provider = embedding_provider
        self.vector_store = vector_store

    @staticmethod
    def _normalize_knowledge_base_id(knowledge_base_id: str) -> str:
        try:
            return str(UUID(knowledge_base_id))
        except ValueError as exc:
            raise InvalidKnowledgeBaseError("Knowledge base was not found.") from exc

    def ensure_knowledge_base(
        self,
        db: Session,
        knowledge_base_id: str | None,
        name: str | None = None,
    ) -> str:
        if knowledge_base_id:
            normalized_id = self._normalize_knowledge_base_id(knowledge_base_id)
            if db.get(KnowledgeBase, normalized_id) is None:
                raise InvalidKnowledgeBaseError("Knowledge base was not found.")
            return normalized_id

        knowledge_base = KnowledgeBase(
            knowledge_base_id=str(uuid4()),
            name=(name or "Knowledge Base").strip()[:200] or "Knowledge Base",
        )
        db.add(knowledge_base)
        db.commit()
        return knowledge_base.knowledge_base_id

    @staticmethod
    def _safe_file_type(filename: str) -> str:
        return PurePath(filename.replace("\\", "/").rsplit("/", maxsplit=1)[-1]).suffix.lower().lstrip(".")[:16]

    def _save_raw(self, document_id: str, file_type: str, content: bytes) -> str:
        storage_key = f"{document_id}.{file_type or 'upload'}"
        file_path = self.settings.document_storage_dir / storage_key
        temp_path: str | None = None
        try:
            self.settings.document_storage_dir.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=self.settings.document_storage_dir, prefix=".upload-", delete=False) as temp_file:
                temp_path = temp_file.name
                temp_file.write(content)
                temp_file.flush()
                os.fsync(temp_file.fileno())
            os.replace(temp_path, file_path)
        except OSError as exc:
            if temp_path:
                Path(temp_path).unlink(missing_ok=True)
            logger.exception("Could not save uploaded document %s", document_id)
            raise DocumentProcessingError("Uploaded file could not be stored.") from exc
        return storage_key

    def _remove_raw(self, storage_key: str | None) -> None:
        if storage_key:
            (self.settings.document_storage_dir / storage_key).unlink(missing_ok=True)

    def _mark_failed(
        self,
        db: Session,
        document: DocumentRecord,
        message: str,
        error_code: str = "document_processing_error",
    ) -> DocumentRecord:
        document.processing_status = "failed"
        document.chunk_count = 0
        document.error_code = error_code[:64]
        document.error_message = message[:500]
        document.updated_at = utc_now()
        db.commit()
        db.refresh(document)
        logger.warning(
            "Document processing failed",
            extra={"document_id": document.document_id, "knowledge_base_id": document.knowledge_base_id, "reason": message},
        )
        return document

    def ingest_document(
        self,
        db: Session,
        knowledge_base_id: str,
        filename: str,
        content: bytes,
    ) -> tuple[DocumentRecord, bool]:
        knowledge_base_id = self._normalize_knowledge_base_id(knowledge_base_id)
        digest = hashlib.sha256(content).hexdigest()
        try:
            document_name = safe_display_name(filename)
            validation_error = None
        except DocumentValidationError as exc:
            document_name = "invalid-upload"
            validation_error = exc
        file_type = self._safe_file_type(document_name)

        existing = db.scalar(
            select(DocumentRecord).where(
                DocumentRecord.knowledge_base_id == knowledge_base_id,
                DocumentRecord.file_hash == digest,
            )
        )
        if existing and existing.processing_status == "completed":
            return existing, True

        if existing:
            document = existing
            document.document_name = document_name
            document.file_type = file_type
            document.processing_status = "processing"
            document.error_code = None
            document.error_message = None
            document.updated_at = utc_now()
        else:
            document = DocumentRecord(
                document_id=str(uuid4()),
                knowledge_base_id=knowledge_base_id,
                document_name=document_name,
                file_hash=digest,
                file_type=file_type,
                processing_status="processing",
                chunk_count=0,
            )
            db.add(document)
        db.commit()
        db.refresh(document)

        try:
            if validation_error:
                raise validation_error
            parsed = parse_document(filename, content, self.settings.max_upload_size_bytes)
            chunks = chunk_document(
                parsed,
                document.document_id,
                chunk_size=self.settings.chunk_size,
                overlap=self.settings.chunk_overlap,
            )
            if not chunks:
                raise EmptyDocumentError("The document contains no extractable text.")
            embeddings = self.embedding_provider.embed_texts([chunk.text for chunk in chunks])
            if len(embeddings) != len(chunks):
                raise EmbeddingError("Embedding provider returned an invalid number of vectors.")
            storage_key = self._save_raw(document.document_id, file_type, content)
            document.storage_key = storage_key
            self.vector_store.add_chunks(knowledge_base_id, chunks, embeddings)
            document.processing_status = "completed"
            document.chunk_count = len(chunks)
            document.error_code = None
            document.error_message = None
            document.updated_at = utc_now()
            db.commit()
            db.refresh(document)
            logger.info(
                "Document indexed",
                extra={
                    "document_id": document.document_id,
                    "knowledge_base_id": knowledge_base_id,
                    "chunk_count": document.chunk_count,
                    "file_type": file_type,
                },
            )
            return document, False
        except DocumentProcessingError as exc:
            failed_document = self._mark_failed(db, document, str(exc), exc.code)
            self.vector_store.delete_document(knowledge_base_id, document.document_id)
            self._remove_raw(failed_document.storage_key)
            failed_document.storage_key = None
            db.commit()
            return failed_document, False

    def record_failed_upload(
        self,
        db: Session,
        knowledge_base_id: str,
        filename: str,
        file_hash: str,
        message: str,
    ) -> tuple[DocumentRecord, bool]:
        knowledge_base_id = self._normalize_knowledge_base_id(knowledge_base_id)
        try:
            document_name = safe_display_name(filename)
        except DocumentValidationError:
            document_name = "invalid-upload"
        file_type = self._safe_file_type(document_name)
        existing = db.scalar(
            select(DocumentRecord).where(
                DocumentRecord.knowledge_base_id == knowledge_base_id,
                DocumentRecord.file_hash == file_hash,
            )
        )
        if existing and existing.processing_status == "completed":
            return existing, True
        if existing:
            document = existing
            document.document_name = document_name
            document.file_type = file_type
        else:
            document = DocumentRecord(
                document_id=str(uuid4()),
                knowledge_base_id=knowledge_base_id,
                document_name=document_name,
                file_hash=file_hash,
                file_type=file_type,
                processing_status="processing",
                chunk_count=0,
            )
            db.add(document)
        db.commit()
        db.refresh(document)
        return self._mark_failed(db, document, message, "file_too_large"), False

    def search(
        self,
        db: Session,
        knowledge_base_id: str,
        query: str,
        top_k: int,
        document_ids: list[str] | None = None,
    ) -> list[SearchResult]:
        knowledge_base_id = self._normalize_knowledge_base_id(knowledge_base_id)
        if db.get(KnowledgeBase, knowledge_base_id) is None:
            raise InvalidKnowledgeBaseError("Knowledge base was not found.")
        normalized_query = query.strip()
        if not normalized_query:
            raise EmptyQueryError("Search query cannot be empty.")
        normalized_document_ids = None
        if document_ids is not None:
            normalized_document_ids = []
            for document_id in document_ids:
                try:
                    normalized_document_ids.append(str(UUID(document_id)))
                except ValueError as exc:
                    raise DocumentValidationError("Document filters must contain valid document identifiers.") from exc
        if db.scalar(
            select(func.count()).select_from(DocumentRecord).where(
                DocumentRecord.knowledge_base_id == knowledge_base_id,
                DocumentRecord.processing_status == "completed",
            )
        ) == 0:
            return []

        query_embedding = self.embedding_provider.embed_query(normalized_query)
        hits = self.vector_store.search(knowledge_base_id, query_embedding, top_k, normalized_document_ids)
        return [
            SearchResult(
                chunk_id=hit.chunk_id,
                document_id=hit.document_id,
                document_name=hit.document_name,
                text=hit.text,
                source_type=hit.source_type,
                page_number=hit.page_number,
                row_number=hit.row_number,
                paragraph_index=hit.paragraph_index,
                distance=hit.distance,
            )
            for hit in hits
        ]

    def get_document_chunks(
        self,
        db: Session,
        knowledge_base_id: str,
        document_id: str,
        limit: int,
    ) -> list[SearchResult]:
        normalized_knowledge_base_id = self._normalize_knowledge_base_id(knowledge_base_id)
        document = self.get_document(db, document_id)
        if document.knowledge_base_id != normalized_knowledge_base_id:
            raise InvalidKnowledgeBaseError("Document does not belong to this knowledge base.")
        return [
            SearchResult(
                chunk_id=hit.chunk_id,
                document_id=hit.document_id,
                document_name=hit.document_name,
                text=hit.text,
                source_type=hit.source_type,
                page_number=hit.page_number,
                row_number=hit.row_number,
                paragraph_index=hit.paragraph_index,
                distance=hit.distance,
            )
            for hit in self.vector_store.get_document_chunks(
                normalized_knowledge_base_id,
                document.document_id,
                limit=limit,
            )
        ]

    def get_document(self, db: Session, document_id: str) -> DocumentRecord:
        try:
            normalized_id = str(UUID(document_id))
        except ValueError as exc:
            raise DocumentNotFoundError("Document was not found.") from exc
        document = db.get(DocumentRecord, normalized_id)
        if document is None:
            raise DocumentNotFoundError("Document was not found.")
        return document

    def get_knowledge_base(self, db: Session, knowledge_base_id: str) -> KnowledgeBaseResponse:
        normalized_id = self._normalize_knowledge_base_id(knowledge_base_id)
        knowledge_base = db.get(KnowledgeBase, normalized_id)
        if knowledge_base is None:
            raise InvalidKnowledgeBaseError("Knowledge base was not found.")
        documents = list(
            db.scalars(
                select(DocumentRecord)
                .where(DocumentRecord.knowledge_base_id == normalized_id)
                .order_by(DocumentRecord.created_at.desc())
            ).all()
        )
        return KnowledgeBaseResponse(
            knowledge_base_id=knowledge_base.knowledge_base_id,
            name=knowledge_base.name,
            created_at=knowledge_base.created_at,
            document_count=len(documents),
            chunk_count=sum(document.chunk_count for document in documents),
            documents=documents,
        )

    def list_knowledge_bases(self, db: Session) -> list[KnowledgeBaseListItem]:
        rows = db.execute(
            select(
                KnowledgeBase.knowledge_base_id,
                KnowledgeBase.name,
                KnowledgeBase.created_at,
                func.count(DocumentRecord.document_id),
                func.coalesce(func.sum(DocumentRecord.chunk_count), 0),
            )
            .outerjoin(DocumentRecord, DocumentRecord.knowledge_base_id == KnowledgeBase.knowledge_base_id)
            .group_by(KnowledgeBase.knowledge_base_id)
            .order_by(KnowledgeBase.created_at.desc())
        ).all()
        return [
            KnowledgeBaseListItem(
                knowledge_base_id=knowledge_base_id,
                name=name,
                created_at=created_at,
                document_count=document_count,
                chunk_count=chunk_count,
            )
            for knowledge_base_id, name, created_at, document_count, chunk_count in rows
        ]

    def delete_document(self, db: Session, document_id: str) -> None:
        document = self.get_document(db, document_id)
        self.vector_store.delete_document(document.knowledge_base_id, document.document_id)
        self._remove_raw(document.storage_key)
        db.delete(document)
        db.commit()
        logger.info(
            "Document deleted",
            extra={"document_id": document.document_id, "knowledge_base_id": document.knowledge_base_id},
        )


@lru_cache
def get_document_service() -> DocumentIntelligenceService:
    settings = get_settings()
    vector_store = ChromaVectorStore(settings.chroma_persist_dir)
    return DocumentIntelligenceService(settings, get_embedding_provider(), vector_store)
