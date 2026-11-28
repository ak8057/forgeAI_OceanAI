from io import BytesIO
from zipfile import BadZipFile

from docx import Document
from docx.opc.exceptions import PackageNotFoundError

from app.services.document_errors import DocumentParseError
from app.services.parsers.common import ParsedDocument, ParsedSegment, create_parsed_document, ensure_extension


def parse_docx(filename: str, content: bytes, file_hash: str | None = None) -> ParsedDocument:
    display_name = ensure_extension(filename, ".docx")
    if not content.startswith(b"PK"):
        raise DocumentParseError("The uploaded file is not a valid DOCX document.")
    try:
        document = Document(BytesIO(content))
    except (BadZipFile, PackageNotFoundError, ValueError, KeyError) as exc:
        raise DocumentParseError("The DOCX document could not be parsed.") from exc

    segments = [
        ParsedSegment(text=paragraph.text, paragraph_index=index)
        for index, paragraph in enumerate(document.paragraphs)
        if paragraph.text.strip()
    ]
    for table in document.tables:
        for row in table.rows:
            row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
            if row_text:
                segments.append(ParsedSegment(text=row_text))
    return create_parsed_document(display_name, "docx", segments, content, file_hash)
