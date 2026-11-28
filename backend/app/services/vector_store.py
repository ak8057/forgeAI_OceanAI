import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import UUID

from app.services.chunking import TextChunk
from app.services.document_errors import VectorStoreError

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class VectorSearchHit:
    chunk_id: str
    document_id: str
    document_name: str
    text: str
    source_type: str
    page_number: int | None
    row_number: int | None
    paragraph_index: int | None
    distance: float


class ChromaVectorStore:
    def __init__(self, persist_directory: Path) -> None:
        try:
            import chromadb

            persist_directory.mkdir(parents=True, exist_ok=True)
            self._client: Any = chromadb.PersistentClient(path=str(persist_directory))
        except Exception as exc:
            logger.exception("Could not initialize persistent vector storage")
            raise VectorStoreError("Persistent vector storage could not be initialized.") from exc

    @staticmethod
    def _collection_name(knowledge_base_id: str) -> str:
        try:
            parsed_id = UUID(knowledge_base_id)
        except ValueError as exc:
            raise VectorStoreError("Invalid knowledge base identifier.") from exc
        return f"kb_{parsed_id.hex}"

    def _get_collection(self, knowledge_base_id: str, create: bool = False) -> Any | None:
        name = self._collection_name(knowledge_base_id)
        try:
            if create:
                return self._client.get_or_create_collection(name=name, metadata={"hnsw:space": "cosine"})
            names = [
                collection if isinstance(collection, str) else collection.name
                for collection in self._client.list_collections()
            ]
            return self._client.get_collection(name=name) if name in names else None
        except Exception as exc:
            logger.exception("Could not access a knowledge base vector collection")
            raise VectorStoreError("Knowledge base vector storage could not be accessed.") from exc

    def add_chunks(
        self,
        knowledge_base_id: str,
        chunks: list[TextChunk],
        embeddings: list[list[float]],
    ) -> None:
        if not chunks:
            return
        if len(chunks) != len(embeddings):
            raise VectorStoreError("Each document chunk must have one embedding.")
        try:
            collection = self._get_collection(knowledge_base_id, create=True)
            collection.add(
                ids=[chunk.chunk_id for chunk in chunks],
                documents=[chunk.text for chunk in chunks],
                embeddings=embeddings,
                metadatas=[
                    {
                        "document_id": chunk.document_id,
                        "document_name": chunk.document_name,
                        "source_type": chunk.source_type,
                        **({"page_number": chunk.page_number} if chunk.page_number is not None else {}),
                        **({"row_number": chunk.row_number} if chunk.row_number is not None else {}),
                        **({"paragraph_index": chunk.paragraph_index} if chunk.paragraph_index is not None else {}),
                    }
                    for chunk in chunks
                ],
            )
        except VectorStoreError:
            raise
        except Exception as exc:
            logger.exception("Could not store document chunks in vector storage")
            raise VectorStoreError("Document chunks could not be stored.") from exc

    def search(
        self,
        knowledge_base_id: str,
        query_embedding: list[float],
        top_k: int,
        document_ids: list[str] | None = None,
    ) -> list[VectorSearchHit]:
        try:
            collection = self._get_collection(knowledge_base_id)
            if collection is None or collection.count() == 0 or document_ids == []:
                return []
            where = {"document_id": {"$in": document_ids}} if document_ids else None
            result = collection.query(
                query_embeddings=[query_embedding],
                n_results=top_k,
                where=where,
                include=["documents", "metadatas", "distances"],
            )
        except VectorStoreError:
            raise
        except Exception as exc:
            logger.exception("Semantic search failed")
            raise VectorStoreError("Semantic search could not be completed.") from exc

        ids = result["ids"][0]
        documents = result["documents"][0]
        metadata_rows = result["metadatas"][0]
        distances = result["distances"][0]
        hits = []
        for chunk_id, text, metadata, distance in zip(ids, documents, metadata_rows, distances, strict=True):
            hits.append(
                VectorSearchHit(
                    chunk_id=chunk_id,
                    document_id=str(metadata["document_id"]),
                    document_name=str(metadata["document_name"]),
                    text=text or "",
                    source_type=str(metadata["source_type"]),
                    page_number=metadata.get("page_number"),
                    row_number=metadata.get("row_number"),
                    paragraph_index=metadata.get("paragraph_index"),
                    distance=float(distance),
                )
            )
        return hits

    def get_document_chunks(self, knowledge_base_id: str, document_id: str, limit: int = 3) -> list[VectorSearchHit]:
        if limit < 1:
            raise ValueError("limit must be greater than zero.")
        try:
            collection = self._get_collection(knowledge_base_id)
            if collection is None:
                return []
            result = collection.get(
                where={"document_id": document_id},
                limit=limit,
                include=["documents", "metadatas"],
            )
        except VectorStoreError:
            raise
        except Exception as exc:
            logger.exception("Could not retrieve representative document chunks")
            raise VectorStoreError("Representative document chunks could not be retrieved.") from exc

        chunks = []
        for chunk_id, text, metadata in zip(
            result["ids"],
            result["documents"],
            result["metadatas"],
            strict=True,
        ):
            chunks.append(
                VectorSearchHit(
                    chunk_id=chunk_id,
                    document_id=str(metadata["document_id"]),
                    document_name=str(metadata["document_name"]),
                    text=text or "",
                    source_type=str(metadata["source_type"]),
                    page_number=metadata.get("page_number"),
                    row_number=metadata.get("row_number"),
                    paragraph_index=metadata.get("paragraph_index"),
                    distance=0.0,
                )
            )
        return chunks

    def delete_document(self, knowledge_base_id: str, document_id: str) -> None:
        try:
            collection = self._get_collection(knowledge_base_id)
            if collection is None:
                return
            collection.delete(where={"document_id": document_id})
        except VectorStoreError:
            raise
        except Exception as exc:
            logger.exception("Could not delete document chunks from vector storage")
            raise VectorStoreError("Document chunks could not be deleted.") from exc
