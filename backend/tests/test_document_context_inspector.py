from app.schemas.intake import DocumentInventory, DocumentPassage
from app.services.document_context_inspector import DocumentContextInspector


def test_normalize_inventory_list_and_known_citation_aliases() -> None:
    knowledge_base_id = "00000000-0000-0000-0000-000000000001"
    document_id = "00000000-0000-0000-0000-000000000002"
    chunk_id = "00000000-0000-0000-0000-000000000003"
    second_document_id = "00000000-0000-0000-0000-000000000004"
    second_chunk_id = "00000000-0000-0000-0000-000000000005"
    passage = DocumentPassage(chunk_id=chunk_id, text="Policy text.")
    second_passage = DocumentPassage(chunk_id=second_chunk_id, text="Other policy text.")
    passages = {
        document_id: {chunk_id: passage},
        second_document_id: {second_chunk_id: second_passage},
    }

    normalized = DocumentContextInspector._normalize_inventory_payload(
        [
            {
                "document_id": document_id,
                "document_name": "policy.pdf",
                "file_type": "pdf",
                "evidence_chunk_ids": [chunk_id],
            },
            {
                "document_id": second_document_id,
                "document_name": "other-policy.pdf",
                "file_type": "pdf",
                "document_contains": [{"statement": "Other policy fact.", "citations": [second_chunk_id]}],
            }
        ],
        knowledge_base_id,
        passages,
    )

    inventory = DocumentInventory.model_validate(normalized)
    validated = DocumentContextInspector._validate_draft(
        inventory,
        {
            "knowledge_base_id": knowledge_base_id,
            "documents": [
                {
                    "document_id": document_id,
                    "document_name": "policy.pdf",
                    "file_type": "pdf",
                },
                {
                    "document_id": second_document_id,
                    "document_name": "other-policy.pdf",
                    "file_type": "pdf",
                },
            ],
        },
        passages,
    )

    assert validated.knowledge_base_id == knowledge_base_id
    assert validated.documents[0].topics == []
    assert validated.documents[0].representative_chunk_ids == [chunk_id]
    assert validated.documents[0].document_contains == []
    assert validated.documents[0].inferred_topics == []
    assert validated.documents[0].representative_passages == [passage]
    assert validated.documents[1].document_contains[0].evidence_chunk_ids == [second_chunk_id]
    assert validated.documents[1].representative_passages == [second_passage]
