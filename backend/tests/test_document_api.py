from io import BytesIO
import hashlib
from uuid import uuid4

import fitz
from docx import Document
from fastapi.testclient import TestClient


def create_pdf() -> bytes:
    pdf = fitz.open()
    pdf.new_page().insert_text((72, 72), "Ocean currents flow through the Pacific.")
    content = pdf.tobytes()
    pdf.close()
    return content


def create_docx() -> bytes:
    document = Document()
    document.add_paragraph("Agent workflows use reusable tools.")
    buffer = BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def test_upload_all_supported_types_and_retrieve_provenance(test_client: TestClient) -> None:
    response = test_client.post(
        "/api/documents/upload",
        files=[
            ("files", ("currents.pdf", create_pdf(), "application/pdf")),
            ("files", ("agents.docx", create_docx(), "application/vnd.openxmlformats-officedocument.wordprocessingml.document")),
            ("files", ("notes.txt", b"Vector search finds useful passages.", "text/plain")),
            ("files", ("people.csv", b"name,role\nAda,Engineer\n", "text/csv")),
        ],
    )

    assert response.status_code == 201
    upload = response.json()
    assert upload["succeeded_count"] == 4
    assert upload["failed_count"] == 0
    assert {document["file_type"] for document in upload["documents"]} == {"pdf", "docx", "txt", "csv"}
    assert all(document["processing_status"] == "completed" for document in upload["documents"])
    assert all(document["chunk_count"] > 0 for document in upload["documents"])
    assert all("storage_key" not in document for document in upload["documents"])
    assert next(doc for doc in upload["documents"] if doc["document_name"] == "notes.txt")["file_hash"] == hashlib.sha256(
        b"Vector search finds useful passages."
    ).hexdigest()

    knowledge_base_id = upload["knowledge_base_id"]
    search_response = test_client.post(
        f"/api/documents/knowledge-bases/{knowledge_base_id}/search",
        json={"query": "Pacific ocean currents", "top_k": 5},
    )
    assert search_response.status_code == 200
    results = search_response.json()["results"]
    assert results
    pdf_result = next(result for result in results if result["document_name"] == "currents.pdf")
    assert pdf_result["page_number"] == 1
    assert pdf_result["source_type"] == "pdf"

    csv_document_id = next(
        document["document_id"] for document in upload["documents"] if document["document_name"] == "people.csv"
    )
    csv_results = test_client.post(
        f"/api/documents/knowledge-bases/{knowledge_base_id}/search",
        json={"query": "Ada Engineer", "document_ids": [csv_document_id]},
    ).json()["results"]
    assert csv_results[0]["row_number"] == 2

    docx_document_id = next(
        document["document_id"] for document in upload["documents"] if document["document_name"] == "agents.docx"
    )
    docx_results = test_client.post(
        f"/api/documents/knowledge-bases/{knowledge_base_id}/search",
        json={"query": "Agent workflows reusable tools", "document_ids": [docx_document_id]},
    ).json()["results"]
    assert docx_results[0]["paragraph_index"] == 0

    knowledge_base = test_client.get(f"/api/documents/knowledge-bases/{knowledge_base_id}")
    assert knowledge_base.status_code == 200
    assert knowledge_base.json()["document_count"] == 4
    assert knowledge_base.json()["chunk_count"] >= 4


def test_duplicate_upload_returns_existing_document(test_client: TestClient) -> None:
    content = b"Repeatable document body for duplicate detection."
    first = test_client.post(
        "/api/documents/upload",
        files=[("files", ("same.txt", content, "text/plain"))],
    )
    knowledge_base_id = first.json()["knowledge_base_id"]
    document_id = first.json()["documents"][0]["document_id"]

    duplicate = test_client.post(
        "/api/documents/upload",
        data={"knowledge_base_id": knowledge_base_id},
        files=[("files", ("renamed.txt", content, "text/plain"))],
    )

    assert duplicate.status_code == 201
    assert duplicate.json()["documents"][0]["duplicate"] is True
    assert duplicate.json()["documents"][0]["document_id"] == document_id
    assert duplicate.json()["documents"][0]["document_name"] == "same.txt"
    assert test_client.get(f"/api/documents/knowledge-bases/{knowledge_base_id}").json()["document_count"] == 1


def test_failed_uploads_are_reported_and_not_indexed(test_client: TestClient) -> None:
    response = test_client.post(
        "/api/documents/upload",
        files=[
            ("files", ("broken.pdf", b"not a pdf", "application/pdf")),
            ("files", ("empty.txt", b"   \n", "text/plain")),
            ("files", ("program.bin", b"content", "application/octet-stream")),
        ],
    )

    assert response.status_code == 201
    body = response.json()
    assert body["succeeded_count"] == 0
    assert body["failed_count"] == 3
    assert all(document["processing_status"] == "failed" for document in body["documents"])
    assert {document["error_code"] for document in body["documents"]} == {
        "document_parse_error",
        "empty_document",
        "unsupported_file_type",
    }
    assert all(document["error_message"] for document in body["documents"])
    assert all(document["chunk_count"] == 0 for document in body["documents"])


def test_no_matching_results_and_empty_knowledge_base(test_client: TestClient) -> None:
    created = test_client.post(
        "/api/documents/upload",
        files=[("files", ("one.txt", b"single indexed document", "text/plain"))],
    )
    knowledge_base_id = created.json()["knowledge_base_id"]

    no_match = test_client.post(
        f"/api/documents/knowledge-bases/{knowledge_base_id}/search",
        json={"query": "single indexed", "document_ids": [str(uuid4())]},
    )
    empty_query = test_client.post(
        f"/api/documents/knowledge-bases/{knowledge_base_id}/search",
        json={"query": "  "},
    )
    invalid_kb = test_client.post(
        "/api/documents/knowledge-bases/not-a-uuid/search",
        json={"query": "search"},
    )

    assert no_match.status_code == 200
    assert no_match.json()["results"] == []
    assert empty_query.status_code == 422
    assert empty_query.json()["error"]["code"] == "empty_query"
    assert invalid_kb.status_code == 404
    assert invalid_kb.json()["error"]["code"] == "invalid_knowledge_base"


def test_document_deletion_removes_metadata_raw_file_and_vectors(test_client: TestClient) -> None:
    upload = test_client.post(
        "/api/documents/upload",
        files=[("files", ("delete-me.txt", b"Document that should be fully removed.", "text/plain"))],
    )
    document = upload.json()["documents"][0]
    knowledge_base_id = upload.json()["knowledge_base_id"]

    deleted = test_client.delete(f"/api/documents/{document['document_id']}")
    get_deleted = test_client.get(f"/api/documents/{document['document_id']}")
    results = test_client.post(
        f"/api/documents/knowledge-bases/{knowledge_base_id}/search",
        json={"query": "fully removed"},
    )
    summary = test_client.get(f"/api/documents/knowledge-bases/{knowledge_base_id}")

    assert deleted.status_code == 200
    assert deleted.json() == {"document_id": document["document_id"], "deleted": True}
    assert get_deleted.status_code == 404
    assert results.json()["results"] == []
    assert summary.json()["document_count"] == 0
    assert summary.json()["chunk_count"] == 0


def test_upload_response_sanitizes_filename_path(test_client: TestClient) -> None:
    response = test_client.post(
        "/api/documents/upload",
        files=[("files", ("../../sensitive.txt", b"Safe display name.", "text/plain"))],
    )

    assert response.status_code == 201
    assert response.json()["documents"][0]["document_name"] == "sensitive.txt"


def test_oversized_upload_is_rejected_with_full_file_hash(test_client: TestClient) -> None:
    service = test_client.app.state.test_document_service
    service.settings.max_upload_size_mb = 1
    content = b"x" * (1024 * 1024 + 17)

    response = test_client.post(
        "/api/documents/upload",
        files=[("files", ("large.txt", content, "text/plain"))],
    )

    assert response.status_code == 201
    document = response.json()["documents"][0]
    assert document["processing_status"] == "failed"
    assert document["error_code"] == "file_too_large"
    assert document["error_message"] == "File exceeds the configured upload size limit."
    assert document["file_hash"] == hashlib.sha256(content).hexdigest()
