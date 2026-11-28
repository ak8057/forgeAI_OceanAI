from io import BytesIO

import fitz
import pytest
from docx import Document

from app.services.document_errors import (
    DocumentParseError,
    EmptyDocumentError,
    DocumentValidationError,
    UnsupportedFileTypeError,
)
from app.services.parsers.common import parse_document
from app.services.parsers.csv_parser import parse_csv
from app.services.parsers.docx_parser import parse_docx
from app.services.parsers.pdf_parser import parse_pdf
from app.services.parsers.txt_parser import parse_txt


def make_pdf(text: str) -> bytes:
    pdf = fitz.open()
    page = pdf.new_page()
    page.insert_text((72, 72), text)
    content = pdf.tobytes()
    pdf.close()
    return content


def make_docx(text: str) -> bytes:
    document = Document()
    document.add_paragraph(text)
    buffer = BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def test_pdf_parser_preserves_page_and_hash() -> None:
    content = make_pdf("Text from page one")

    parsed = parse_pdf("report.pdf", content)

    assert parsed.document_name == "report.pdf"
    assert parsed.file_type == "pdf"
    assert parsed.file_hash
    assert parsed.processing_status == "completed"
    assert parsed.segments[0].page_number == 1
    assert "Text from page one" in parsed.extracted_text


def test_docx_parser_preserves_paragraph_index_and_table_text() -> None:
    document = Document()
    document.add_paragraph("First paragraph")
    document.add_paragraph("Second paragraph")
    table = document.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "Name"
    table.cell(0, 1).text = "Ada"
    buffer = BytesIO()
    document.save(buffer)

    parsed = parse_docx("notes.docx", buffer.getvalue())

    assert parsed.file_type == "docx"
    assert parsed.segments[0].paragraph_index == 0
    assert parsed.segments[1].paragraph_index == 1
    assert "Name | Ada" in parsed.extracted_text


def test_txt_parser_decodes_utf8_and_preserves_filename_leaf() -> None:
    parsed = parse_txt("../private/notes.txt", b"\xef\xbb\xbfHello, ForgeAI")

    assert parsed.document_name == "notes.txt"
    assert parsed.file_type == "txt"
    assert parsed.extracted_text == "Hello, ForgeAI"
    assert parsed.segments[0].page_number is None


def test_csv_parser_preserves_row_number_and_header_context() -> None:
    parsed = parse_csv("people.csv", b"name,role\nAda,Engineer\nGrace,Researcher\n")

    assert parsed.file_type == "csv"
    assert parsed.segments[0].row_number == 2
    assert parsed.segments[0].text == "name: Ada | role: Engineer"


@pytest.mark.parametrize(
    ("filename", "content", "error"),
    [
        ("bad.pdf", b"%PDF-not-a-valid-document", DocumentParseError),
        ("bad.docx", b"not a zip package", DocumentParseError),
        ("empty.txt", b"  \n", EmptyDocumentError),
        ("binary.txt", b"\x00\x01", DocumentParseError),
        ("unsupported.exe", b"anything", UnsupportedFileTypeError),
    ],
)
def test_parser_rejects_invalid_or_unsupported_uploads(
    filename: str,
    content: bytes,
    error: type[Exception],
) -> None:
    with pytest.raises(error):
        parse_document(filename, content, max_size_bytes=1000)


def test_upload_size_limit_is_enforced() -> None:
    with pytest.raises(DocumentValidationError, match="size limit"):
        parse_document("large.txt", b"x" * 11, max_size_bytes=10)
