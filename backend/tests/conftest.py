from pathlib import Path
from typing import Iterator

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.core.config import Settings
from app.core.config import get_settings
from app.core.database import Base, get_db
from app.main import app
from app.services.document_intelligence import DocumentIntelligenceService, get_document_service
from app.services.llm_provider import get_llm_provider
from app.services.mock_llm import MockLLMProvider
from app.services.vector_store import ChromaVectorStore
from tests.fakes import MockEmbeddingProvider


@pytest.fixture
def temporary_storage(tmp_path: Path) -> Path:
    return tmp_path


@pytest.fixture
def mock_embeddings() -> MockEmbeddingProvider:
    return MockEmbeddingProvider()


@pytest.fixture
def document_service(
    temporary_storage: Path,
    mock_embeddings: MockEmbeddingProvider,
) -> DocumentIntelligenceService:
    settings = Settings(
        _env_file=None,
        document_storage_dir=temporary_storage / "uploads",
        chroma_persist_dir=temporary_storage / "chroma",
        database_url=f"sqlite:///{temporary_storage / 'service.db'}",
        chunk_size=128,
        chunk_overlap=24,
    )
    return DocumentIntelligenceService(
        settings,
        mock_embeddings,
        ChromaVectorStore(settings.chroma_persist_dir),
    )


@pytest.fixture
def test_client(
    temporary_storage: Path,
    mock_embeddings: MockEmbeddingProvider,
) -> Iterator[TestClient]:
    test_engine = create_engine(
        f"sqlite:///{temporary_storage / 'api.db'}",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=test_engine)
    test_session = sessionmaker(bind=test_engine, autoflush=False, autocommit=False)

    def override_get_db():
        db = test_session()
        try:
            yield db
        finally:
            db.close()

    settings = Settings(
        _env_file=None,
        document_storage_dir=temporary_storage / "api-uploads",
        chroma_persist_dir=temporary_storage / "api-chroma",
        requirements_storage_dir=temporary_storage / "requirements",
        database_url=f"sqlite:///{temporary_storage / 'api.db'}",
        chunk_size=128,
        chunk_overlap=24,
    )
    service = DocumentIntelligenceService(
        settings,
        mock_embeddings,
        ChromaVectorStore(settings.chroma_persist_dir),
    )
    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_document_service] = lambda: service
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_llm_provider] = lambda: MockLLMProvider()
    app.state.test_document_service = service
    app.state.test_settings = settings
    app.state.test_session = test_session
    with TestClient(app) as client:
        yield client
    app.dependency_overrides.clear()
    del app.state.test_document_service
    del app.state.test_settings
    del app.state.test_session
    test_engine.dispose()
