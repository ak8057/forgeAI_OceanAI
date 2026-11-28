import sys
from types import SimpleNamespace

from app.services.chunking import chunk_document
from app.services.embeddings import EmbeddingProvider, SentenceTransformerEmbedding
from app.services.parsers.common import ParsedDocument, ParsedSegment
from tests.fakes import MockEmbeddingProvider


def test_chunking_overlaps_without_losing_text_and_preserves_provenance() -> None:
    source_text = "abcdefghijklmnop"
    parsed = ParsedDocument(
        document_name="source.txt",
        file_hash="hash",
        file_type="txt",
        extracted_text=source_text,
        segments=[ParsedSegment(text=source_text, page_number=3, paragraph_index=7)],
    )

    chunks = chunk_document(parsed, "document-id", chunk_size=8, overlap=3)

    assert [chunk.text for chunk in chunks] == ["abcdefgh", "fghijklm", "klmnop"]
    reconstructed = chunks[0].text + "".join(chunk.text[3:] for chunk in chunks[1:])
    assert reconstructed == source_text
    assert len({chunk.chunk_id for chunk in chunks}) == len(chunks)
    assert all(chunk.document_id == "document-id" for chunk in chunks)
    assert all(chunk.document_name == "source.txt" for chunk in chunks)
    assert all(chunk.page_number == 3 and chunk.paragraph_index == 7 for chunk in chunks)


def test_short_document_creates_one_nonempty_chunk() -> None:
    parsed = ParsedDocument("short.txt", "hash", "txt", "tiny", [ParsedSegment(text="tiny")])

    chunks = chunk_document(parsed, "doc", chunk_size=1000, overlap=150)

    assert len(chunks) == 1
    assert chunks[0].text == "tiny"


def test_embedding_provider_interface_supports_batches_and_queries() -> None:
    provider: EmbeddingProvider = MockEmbeddingProvider()

    batch = provider.embed_texts(["ocean waves", "forge agents"])
    query = provider.embed_query("ocean waves")

    assert len(batch) == 2
    assert len(batch[0]) == 64
    assert query == batch[0]


def test_sentence_transformer_model_is_loaded_once_on_demand(monkeypatch) -> None:
    class FakeVectorBatch(list):
        def tolist(self) -> list[list[float]]:
            return list(self)

    class FakeModel:
        def __init__(self, model_name: str) -> None:
            assert model_name == "mock-model"

        def encode(self, texts: list[str], **_: object) -> FakeVectorBatch:
            return FakeVectorBatch([[float(len(text)), 1.0] for text in texts])

    monkeypatch.setitem(sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=FakeModel))
    provider = SentenceTransformerEmbedding("mock-model")

    first = provider.embed_texts(["one"])
    second = provider.embed_texts(["two", "three"])

    assert first == [[3.0, 1.0]]
    assert second == [[3.0, 1.0], [5.0, 1.0]]
