from uuid import uuid4

from app.services.parsers.common import ParsedDocument
from pydantic import BaseModel


class TextChunk(BaseModel):
    chunk_id: str
    document_id: str
    document_name: str
    text: str
    source_type: str
    page_number: int | None = None
    row_number: int | None = None
    paragraph_index: int | None = None


def chunk_document(
    document: ParsedDocument,
    document_id: str,
    chunk_size: int = 1000,
    overlap: int = 150,
) -> list[TextChunk]:
    if chunk_size < 1:
        raise ValueError("chunk_size must be greater than zero.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be non-negative and smaller than chunk_size.")

    chunks: list[TextChunk] = []
    step = chunk_size - overlap
    for segment in document.segments:
        if not segment.text.strip():
            continue
        start = 0
        while start < len(segment.text):
            text = segment.text[start : start + chunk_size]
            if text.strip():
                chunks.append(
                    TextChunk(
                        chunk_id=str(uuid4()),
                        document_id=document_id,
                        document_name=document.document_name,
                        text=text,
                        source_type=document.file_type,
                        page_number=segment.page_number,
                        row_number=segment.row_number,
                        paragraph_index=segment.paragraph_index,
                    )
                )
            if start + chunk_size >= len(segment.text):
                break
            start += step
    return chunks
