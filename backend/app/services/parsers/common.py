import hashlib
from dataclasses import dataclass
from pathlib import PurePath
from typing import Callable

from app.services.document_errors import (
    DocumentValidationError,
    EmptyDocumentError,
    UnsupportedFileTypeError,
)


@dataclass(frozen=True)
class ParsedSegment:
    text: str
    page_number: int | None = None
    paragraph_index: int | None = None
    row_number: int | None = None


@dataclass(frozen=True)
class ParsedDocument:
    document_name: str
    file_hash: str
    file_type: str
    extracted_text: str
    segments: list[ParsedSegment]
    processing_status: str = "completed"


Parser = Callable[[str, bytes, str | None], ParsedDocument]


def safe_display_name(filename: str) -> str:
    if "\x00" in filename:
        raise DocumentValidationError("Filename contains invalid characters.")
    leaf_name = filename.replace("\\", "/").rsplit("/", maxsplit=1)[-1].strip()
    if not leaf_name or len(leaf_name) > 255:
        raise DocumentValidationError("Filename is empty or too long.")
    return leaf_name


def create_parsed_document(
    filename: str,
    file_type: str,
    segments: list[ParsedSegment],
    content: bytes,
    file_hash: str | None = None,
) -> ParsedDocument:
    nonempty_segments = [segment for segment in segments if segment.text.strip()]
    if not nonempty_segments:
        raise EmptyDocumentError("The document contains no extractable text.")
    return ParsedDocument(
        document_name=safe_display_name(filename),
        file_hash=file_hash or hashlib.sha256(content).hexdigest(),
        file_type=file_type,
        extracted_text="\n".join(segment.text for segment in nonempty_segments),
        segments=nonempty_segments,
    )


def ensure_extension(filename: str, expected_extension: str) -> str:
    display_name = safe_display_name(filename)
    if PurePath(display_name).suffix.lower() != expected_extension:
        raise UnsupportedFileTypeError(f"Expected a {expected_extension} file.")
    return display_name


def parse_document(filename: str, content: bytes, max_size_bytes: int) -> ParsedDocument:
    from app.services.parsers.csv_parser import parse_csv
    from app.services.parsers.docx_parser import parse_docx
    from app.services.parsers.pdf_parser import parse_pdf
    from app.services.parsers.txt_parser import parse_txt

    display_name = safe_display_name(filename)
    if len(content) > max_size_bytes:
        raise DocumentValidationError("File exceeds the configured upload size limit.")
    if not content:
        raise EmptyDocumentError("The uploaded file is empty.")

    parsers: dict[str, Parser] = {
        ".pdf": parse_pdf,
        ".docx": parse_docx,
        ".txt": parse_txt,
        ".csv": parse_csv,
    }
    extension = PurePath(display_name).suffix.lower()
    parser = parsers.get(extension)
    if parser is None:
        raise UnsupportedFileTypeError("Supported file types are PDF, DOCX, TXT, and CSV.")
    return parser(display_name, content, hashlib.sha256(content).hexdigest())
