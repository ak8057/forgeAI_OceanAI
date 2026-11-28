from app.services.document_errors import DocumentParseError
from app.services.parsers.common import ParsedDocument, ParsedSegment, create_parsed_document, ensure_extension


def parse_txt(filename: str, content: bytes, file_hash: str | None = None) -> ParsedDocument:
    display_name = ensure_extension(filename, ".txt")
    if b"\x00" in content:
        raise DocumentParseError("The text file contains binary data.")
    try:
        text = content.decode("utf-8-sig", errors="strict")
    except UnicodeDecodeError as exc:
        raise DocumentParseError("Text files must use UTF-8 encoding.") from exc
    return create_parsed_document(
        display_name,
        "txt",
        [ParsedSegment(text=text)],
        content,
        file_hash,
    )
