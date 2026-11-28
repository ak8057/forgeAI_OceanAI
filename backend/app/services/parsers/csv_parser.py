import csv
from io import StringIO

from app.services.document_errors import DocumentParseError
from app.services.parsers.common import ParsedDocument, ParsedSegment, create_parsed_document, ensure_extension


def parse_csv(filename: str, content: bytes, file_hash: str | None = None) -> ParsedDocument:
    display_name = ensure_extension(filename, ".csv")
    if b"\x00" in content:
        raise DocumentParseError("The CSV file contains binary data.")
    try:
        text = content.decode("utf-8-sig", errors="strict")
        reader = csv.reader(StringIO(text, newline=""), strict=True)
        rows = [(reader.line_num, row) for row in reader]
    except (UnicodeDecodeError, csv.Error) as exc:
        raise DocumentParseError("The CSV file could not be parsed as UTF-8 CSV.") from exc

    nonempty_rows = [(line_number, row) for line_number, row in rows if any(cell.strip() for cell in row)]
    if not nonempty_rows:
        return create_parsed_document(display_name, "csv", [], content, file_hash)

    header_line, header = nonempty_rows[0]
    segments: list[ParsedSegment] = []
    if len(nonempty_rows) == 1:
        segments.append(ParsedSegment(text=" | ".join(header), row_number=header_line))
    else:
        for row_number, values in nonempty_rows[1:]:
            cells = []
            for index, value in enumerate(values):
                if not value.strip():
                    continue
                label = header[index].strip() if index < len(header) else f"column_{index + 1}"
                cells.append(f"{label}: {value.strip()}")
            if cells:
                segments.append(ParsedSegment(text=" | ".join(cells), row_number=row_number))
    return create_parsed_document(display_name, "csv", segments, content, file_hash)
