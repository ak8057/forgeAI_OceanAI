import hashlib

from app.services.embeddings import EmbeddingProvider


class MockEmbeddingProvider(EmbeddingProvider):
    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        vectors = []
        for text in texts:
            vector = [0.0] * 64
            for word in text.lower().split():
                digest = hashlib.sha256(word.encode("utf-8")).digest()
                index = int.from_bytes(digest[:2], "big") % len(vector)
                vector[index] += 1.0
            magnitude = sum(value * value for value in vector) ** 0.5
            vectors.append([value / magnitude if magnitude else value for value in vector])
        return vectors
