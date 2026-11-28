class DocumentProcessingError(Exception):
    code = "document_processing_error"


class DocumentValidationError(DocumentProcessingError):
    code = "invalid_document"


class UnsupportedFileTypeError(DocumentValidationError):
    code = "unsupported_file_type"


class EmptyDocumentError(DocumentValidationError):
    code = "empty_document"


class DocumentParseError(DocumentValidationError):
    code = "document_parse_error"


class EmptyQueryError(DocumentValidationError):
    code = "empty_query"


class EmbeddingError(DocumentProcessingError):
    code = "embedding_error"


class VectorStoreError(DocumentProcessingError):
    code = "vector_store_error"


class InvalidKnowledgeBaseError(DocumentProcessingError):
    code = "invalid_knowledge_base"


class DocumentNotFoundError(DocumentProcessingError):
    code = "document_not_found"
