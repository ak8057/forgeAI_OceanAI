import json
import time
from collections import deque
from typing import Any

from app.services.llm_provider import LLMProvider, LLMResult


class MockLLMProvider(LLMProvider):
    provider_name = "mock"
    model_name = "deterministic-mock"

    def __init__(self, responses: list[str] | None = None) -> None:
        self._responses = deque(responses or [])

    @staticmethod
    def _input_payload(prompt: str) -> dict[str, Any]:
        marker = "INPUT_JSON:\n"
        start = prompt.rfind(marker)
        if start < 0:
            return {}
        raw = prompt[start + len(marker) :].lstrip()
        try:
            value, _ = json.JSONDecoder().raw_decode(raw)
            return value if isinstance(value, dict) else {}
        except json.JSONDecodeError:
            return {}

    def _default_response(self, format_name: str, user_prompt: str) -> str:
        payload = self._input_payload(user_prompt)
        if format_name == "DocumentInventory":
            documents = []
            for document in payload.get("documents", []):
                passages = document.get("passages", [])
                documents.append(
                    {
                        "document_id": document["document_id"],
                        "document_name": document["document_name"],
                        "file_type": document["file_type"],
                        "topics": [],
                        "document_contains": [],
                        "inferred_topics": [],
                        "representative_chunk_ids": [passage["chunk_id"] for passage in passages],
                    }
                )
            response = {"knowledge_base_id": payload.get("knowledge_base_id"), "documents": documents}
        elif format_name == "InterviewTurn":
            brief = payload.get("brief") or "the requested agent"
            response = {
                "analysis": {
                    "agent_purpose": brief,
                    "intended_audience": "Not specified in the brief",
                    "must_answer_topics": [],
                    "must_refuse_topics": [],
                    "user_requested_capabilities": [],
                    "ambiguities": [],
                    "missing_requirements": [],
                },
                "next_question": None,
                "interview_complete": True,
            }
        elif format_name == "RequirementsDocument":
            brief = payload.get("brief") or "A purpose described in the original brief."
            analysis = payload.get("analysis") or {}
            inventory = payload.get("document_inventory") or {}
            documents = inventory.get("documents", [])
            audience = analysis.get("intended_audience") or "Not specified by the user"
            response = {
                "agent_name": "ForgeAI Agent",
                "agent_description": brief[:1000],
                "business_objective": brief,
                "target_audience": [audience],
                "tone_and_personality": "Clear, professional, and helpful.",
                "scope": [brief],
                "must_answer_topics": analysis.get("must_answer_topics", []),
                "must_refuse_topics": analysis.get("must_refuse_topics", []),
                "grounding_policy": {
                    "instructions": "Use only verified information and clearly state when information is unknown.",
                    "require_citations": bool(documents),
                    "say_when_unknown": True,
                },
                "citation_policy": {
                    "format": "Document name and available page or row reference.",
                    "cite_document_name": True,
                    "cite_page_or_row_when_available": True,
                },
                "expected_output_format": "Natural-language response.",
                "required_capabilities": analysis.get("must_answer_topics", []),
                "user_requested_capabilities": analysis.get("user_requested_capabilities", []),
                "document_supported_information": [],
                "required_tools": [],
                "document_sources": [
                    {
                        "document_id": document["document_id"],
                        "document_name": document["document_name"],
                        "file_type": document["file_type"],
                    }
                    for document in documents
                ],
                "assumptions": [],
                "unverified_assumptions": [],
                "unresolved_questions": analysis.get("missing_requirements", []),
            }
        elif format_name == "AgentGenerationPlan":
            response = {
                "ordered_capability_ids": [
                    item["requirement_id"]
                    for item in payload.get("supported_capabilities", [])
                ]
            }
        elif format_name in {"DiagnosticProbe", "Probe"}:
            response = {"status": "ok"}
        else:
            response = {"ok": True}
        return json.dumps(response)

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        response_format: dict[str, Any] | None = None,
        max_output_tokens: int | None = None,
    ) -> LLMResult:
        started = time.perf_counter()
        if self._responses:
            content = self._responses.popleft()
        elif response_format and response_format.get("json_schema"):
            format_name = response_format["json_schema"].get("name", "")
            content = self._default_response(format_name, user_prompt)
        elif "RUNTIME_REQUEST_JSON:\n" in user_prompt:
            marker = "RUNTIME_REQUEST_JSON:\n"
            raw = user_prompt.split(marker, 1)[1].lstrip()
            try:
                req = json.loads(raw)
            except json.JSONDecodeError:
                req = {}
            passages = req.get("retrieved_passages") or []
            if passages:
                top = passages[0]
                snippet = top["text"].strip().splitlines()[0][:240]
                content = f"{snippet} [[doc={top['document_id']};chunk={top['chunk_id']}]]"
            else:
                content = "I cannot answer because the assigned sources do not establish that."
        else:
            content = "READY"
        return LLMResult(
            content=content,
            provider=self.provider_name,
            model=self.model_name,
            latency_ms=(time.perf_counter() - started) * 1000,
        )
