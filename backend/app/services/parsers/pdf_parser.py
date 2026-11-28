from app.services.document_errors import DocumentParseError
from app.services.parsers.common import ParsedDocument, ParsedSegment, create_parsed_document, ensure_extension


def parse_pdf(filename: str, content: bytes, file_hash: str | None = None) -> ParsedDocument:
    import fitz

    display_name = ensure_extension(filename, ".pdf")
    if not content.startswith(b"%PDF-"):
        raise DocumentParseError("The uploaded file is not a valid PDF.")
    try:
        with fitz.open(stream=content, filetype="pdf") as pdf:
            if pdf.is_encrypted:
                raise DocumentParseError("Encrypted PDF files are not supported.")
            segments = [
                ParsedSegment(text=page.get_text(), page_number=page_number)
                for page_number, page in enumerate(pdf, start=1)
            ]
    except DocumentParseError:
        raise
    except (fitz.FileDataError, RuntimeError) as exc:
        raise DocumentParseError("The PDF could not be parsed.") from exc
    return create_parsed_document(display_name, "pdf", segments, content, file_hash)
