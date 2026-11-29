import hashlib
import json

from app.services.embeddings import EmbeddingProvider
from app.services.llm_provider import LLMResult
from app.services.mock_llm import MockLLMProvider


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


class InterviewQuestionMockProvider(MockLLMProvider):
    def __init__(self, complete_after: int | None = None) -> None:
        super().__init__()
        self.complete_after = complete_after

    def complete(self, system_prompt, user_prompt, response_format=None, max_output_tokens=None):
        if response_format and response_format.get("json_schema", {}).get("name") == "InterviewTurn":
            payload = self._input_payload(user_prompt)
            questions_asked = payload.get("questions_already_asked", 0)
            complete = self.complete_after is not None and questions_asked >= self.complete_after
            response = {
                "analysis": {
                    "agent_purpose": payload.get("brief", "Test agent"),
                    "intended_audience": "Test users",
                    "must_answer_topics": [],
                    "must_refuse_topics": [],
                    "user_requested_capabilities": [],
                    "ambiguities": [],
                    "missing_requirements": [],
                },
                "next_question": None if complete else {
                    "question": f"Clarification {questions_asked + 1}?",
                    "rationale": "A test-only clarification.",
                },
                "interview_complete": complete,
            }
            return LLMResult(
                content=json.dumps(response),
                provider=self.provider_name,
                model=self.model_name,
                latency_ms=0.1,
            )
        return super().complete(system_prompt, user_prompt, response_format)
