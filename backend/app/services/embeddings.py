import logging
from abc import ABC, abstractmethod
from functools import lru_cache
from threading import Lock
from typing import Any

from app.core.config import get_settings
from app.services.document_errors import EmbeddingError

logger = logging.getLogger(__name__)


class EmbeddingProvider(ABC):
    @abstractmethod
    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        raise NotImplementedError

    def embed_query(self, query: str) -> list[float]:
        embeddings = self.embed_texts([query])
        if len(embeddings) != 1:
            raise EmbeddingError("Embedding provider returned an invalid query embedding.")
        return embeddings[0]


class SentenceTransformerEmbedding(EmbeddingProvider):
    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self._model: Any | None = None
        self._model_lock = Lock()

    def _get_model(self) -> Any:
        if self._model is None:
            with self._model_lock:
                if self._model is None:
                    try:
                        from sentence_transformers import SentenceTransformer

                        self._model = SentenceTransformer(self.model_name)
                    except Exception as exc:
                        logger.exception("Could not load embedding model %s", self.model_name)
                        raise EmbeddingError("The configured embedding model could not be loaded.") from exc
        return self._model

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        try:
            vectors = self._get_model().encode(
                texts,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            return vectors.tolist()
        except EmbeddingError:
            raise
        except Exception as exc:
            logger.exception("Embedding generation failed")
            raise EmbeddingError("The configured embedding model failed to create embeddings.") from exc


@lru_cache
def get_embedding_provider() -> EmbeddingProvider:
    return SentenceTransformerEmbedding(get_settings().embedding_model_name)
