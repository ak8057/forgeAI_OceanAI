from uuid import uuid4

from app.services.chunking import TextChunk
from app.services.vector_store import ChromaVectorStore
from tests.fakes import MockEmbeddingProvider


def test_chroma_persistence_search_filter_and_namespace_isolation(tmp_path) -> None:
    embedder = MockEmbeddingProvider()
    store = ChromaVectorStore(tmp_path / "vectors")
    knowledge_base_id = str(uuid4())
    other_knowledge_base_id = str(uuid4())
    document_id = str(uuid4())
    chunk = TextChunk(
        chunk_id=str(uuid4()),
        document_id=document_id,
        document_name="ocean.txt",
        text="ocean waves and tides",
        source_type="txt",
        page_number=2,
    )
    store.add_chunks(knowledge_base_id, [chunk], embedder.embed_texts([chunk.text]))
    store.add_chunks(
        other_knowledge_base_id,
        [
            TextChunk(
                chunk_id=str(uuid4()),
                document_id=str(uuid4()),
                document_name="other.txt",
                text="unrelated forest information",
                source_type="txt",
            )
        ],
        embedder.embed_texts(["unrelated forest information"]),
    )

    reopened_store = ChromaVectorStore(tmp_path / "vectors")
    results = reopened_store.search(knowledge_base_id, embedder.embed_query("ocean waves"), 5)
    filtered_out = reopened_store.search(knowledge_base_id, embedder.embed_query("ocean waves"), 5, [str(uuid4())])
    isolated = reopened_store.search(other_knowledge_base_id, embedder.embed_query("ocean waves"), 5)

    assert len(results) == 1
    assert results[0].document_id == document_id
    assert results[0].page_number == 2
    assert results[0].distance >= 0
    assert filtered_out == []
    assert isolated[0].document_name == "other.txt"


def test_search_on_empty_or_unknown_collection_returns_no_results(tmp_path) -> None:
    store = ChromaVectorStore(tmp_path / "empty-vectors")

    assert store.search(str(uuid4()), [0.1, 0.2], 5) == []
