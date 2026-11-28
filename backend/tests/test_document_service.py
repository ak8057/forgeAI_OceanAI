import hashlib

from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from app.core.database import Base
from app.models.documents import DocumentRecord
from app.services.document_intelligence import DocumentIntelligenceService
from app.services.vector_store import ChromaVectorStore


def test_service_persists_raw_document_and_deletes_all_document_state(document_service) -> None:
    engine = create_engine(
        document_service.settings.database_url,
        connect_args={"check_same_thread": False},
    )
    Base.metadata.create_all(bind=engine)
    content = b"An indexed document that will be deleted."

    with Session(engine) as db:
        knowledge_base_id = document_service.ensure_knowledge_base(db, None, "Test KB")
        document, duplicate = document_service.ingest_document(db, knowledge_base_id, "delete.txt", content)
        raw_path = document_service.settings.document_storage_dir / document.storage_key

        assert duplicate is False
        assert document.processing_status == "completed"
        assert raw_path.is_file()
        assert document.chunk_count > 0

        restarted_service = DocumentIntelligenceService(
            document_service.settings,
            document_service.embedding_provider,
            ChromaVectorStore(document_service.settings.chroma_persist_dir),
        )
        persisted_results = restarted_service.search(db, knowledge_base_id, "indexed document", 5)
        assert persisted_results
        assert persisted_results[0].document_id == document.document_id

        document_service.delete_document(db, document.document_id)

        assert not raw_path.exists()
        assert db.scalar(select(DocumentRecord).where(DocumentRecord.document_id == document.document_id)) is None
        assert document_service.search(db, knowledge_base_id, "indexed document", 5) == []
    engine.dispose()


def test_failed_parse_persists_hash_and_status_without_raw_file(document_service) -> None:
    engine = create_engine(
        document_service.settings.database_url,
        connect_args={"check_same_thread": False},
    )
    Base.metadata.create_all(bind=engine)
    content = b"\x00corrupted"

    with Session(engine) as db:
        knowledge_base_id = document_service.ensure_knowledge_base(db, None)
        document, duplicate = document_service.ingest_document(db, knowledge_base_id, "bad.txt", content)

        assert duplicate is False
        assert document.processing_status == "failed"
        assert document.file_hash == hashlib.sha256(content).hexdigest()
        assert document.storage_key is None
    engine.dispose()
