from typing import Literal
from copy import deepcopy

import httpx
import pytest
from pydantic import BaseModel

import app.services.llm_provider as llm_module
from app.core.config import Settings
from app.services.llm_errors import LLMConfigurationError, LLMOutputError, LLMProviderError, LLMRateLimitError
from app.services.llm_provider import GroqProvider, OllamaProvider, OpenAICompatibleProvider
from app.services.mock_llm import MockLLMProvider


class Probe(BaseModel):
    status: Literal["ok"]


class FakeClient:
    def __init__(self, responses: list[httpx.Response], capture: list[dict]) -> None:
        self.responses = responses
        self.capture = capture

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return False

    def post(self, url, headers, json):
        self.capture.append({"url": url, "headers": headers, "json": deepcopy(json)})
        return self.responses.pop(0)


def api_response(status: int, body: dict, headers: dict | None = None) -> httpx.Response:
    return httpx.Response(
        status,
        json=body,
        headers=headers,
        request=httpx.Request("POST", "https://llm.example/v1/chat/completions"),
    )


def provider_settings(**overrides) -> Settings:
    values = {
        "_env_file": None,
        "llm_provider": "openai-compatible",
        "llm_base_url": "https://llm.example/v1",
        "llm_model": "test-model",
        "llm_api_key": "test-key-not-a-secret",
        "llm_max_retries": 0,
    }
    values.update(overrides)
    return Settings(**values)


def install_fake_client(monkeypatch, responses: list[httpx.Response]) -> list[dict]:
    requests: list[dict] = []
    monkeypatch.setattr(
        llm_module.httpx,
        "Client",
        lambda **kwargs: FakeClient(responses, requests),
    )
    return requests


def test_mock_provider_returns_valid_structured_schema() -> None:
    result, metadata = MockLLMProvider().generate_structured(
        Probe,
        "system",
        "diagnostic",
    )

    assert result.status == "ok"
    assert metadata.provider == "mock"


def test_structured_generation_retries_invalid_json_bounded() -> None:
    provider = MockLLMProvider(responses=["not-json", "still-not-json"])

    with pytest.raises(LLMOutputError):
        provider.generate_structured(Probe, "system", "diagnostic", retries=1)

    assert len(provider._responses) == 0


def test_structured_generation_retries_semantic_validation_error() -> None:
    provider = MockLLMProvider(responses=['{"status":"not-ok"}', '{"status":"ok"}'])

    result, _ = provider.generate_structured(Probe, "system", "diagnostic", retries=1)

    assert result.status == "ok"
    assert len(provider._responses) == 0


def test_structured_generation_validates_normalized_json_shape() -> None:
    provider = MockLLMProvider(responses=['["ok"]'])

    result, _ = provider.generate_structured(
        Probe,
        "system",
        "diagnostic",
        normalize_payload=lambda value: {"status": value[0]} if isinstance(value, list) else value,
    )

    assert result.status == "ok"


def test_groq_requires_api_key_without_network_request() -> None:
    provider = GroqProvider(
        provider_settings(
            llm_provider="groq",
            llm_base_url="https://api.groq.com/openai/v1",
            llm_api_key=None,
        )
    )

    with pytest.raises(LLMConfigurationError):
        provider.generate_text("system", "request")


def test_openai_compatible_falls_back_to_json_object_when_schema_format_is_unsupported(monkeypatch) -> None:
    requests = install_fake_client(
        monkeypatch,
        [
            api_response(400, {"error": {"message": "response_format json_schema is not supported"}}),
            api_response(
                200,
                {
                    "choices": [{"message": {"content": '{"status":"ok"}'}}],
                    "usage": {"prompt_tokens": 4, "completion_tokens": 2},
                },
            ),
        ],
    )
    provider = OpenAICompatibleProvider(provider_settings())

    result, metadata = provider.generate_structured(Probe, "system", "request")

    assert result.status == "ok"
    assert metadata.prompt_tokens == 4
    assert requests[0]["json"]["max_completion_tokens"] == provider_settings().llm_max_output_tokens
    assert requests[0]["json"]["response_format"]["type"] == "json_schema"
    assert requests[1]["json"]["response_format"] == {"type": "json_object"}
    assert requests[0]["headers"]["Authorization"].startswith("Bearer ")


def test_ollama_adapter_uses_json_mode_without_authorization(monkeypatch) -> None:
    requests = install_fake_client(
        monkeypatch,
        [api_response(200, {"choices": [{"message": {"content": '{"status":"ok"}'}}]})],
    )
    provider = OllamaProvider(
        provider_settings(
            llm_provider="ollama",
            llm_base_url="http://localhost:11434/v1",
            llm_api_key=None,
        )
    )

    result, _ = provider.generate_structured(Probe, "system", "request")

    assert result.status == "ok"
    assert requests[0]["json"]["response_format"] == {"type": "json_object"}
    assert "Authorization" not in requests[0]["headers"]


def test_ollama_surfaces_provider_errors(monkeypatch) -> None:
    install_fake_client(
        monkeypatch,
        [api_response(503, {"error": {"message": "service unavailable"}})],
    )
    provider = OllamaProvider(
        provider_settings(
            llm_provider="ollama",
            llm_base_url="http://localhost:11434/v1",
            llm_api_key=None,
        )
    )

    with pytest.raises(LLMProviderError):
        provider.generate_text("system", "request")


def test_retry_after_uses_groq_token_limit_reset_header() -> None:
    response = httpx.Response(
        429,
        headers={
            "x-ratelimit-remaining-tokens": "0",
            "x-ratelimit-reset-tokens": "23.16s",
        },
        request=httpx.Request("POST", "https://llm.example/v1/chat/completions"),
    )
    provider = OpenAICompatibleProvider(provider_settings())

    assert provider._retry_after_seconds(response) == pytest.approx(23.16)


def test_retry_after_uses_token_reset_when_remaining_tokens_are_positive() -> None:
    response = httpx.Response(
        429,
        headers={
            "x-ratelimit-remaining-tokens": "4912",
            "x-ratelimit-reset-tokens": "23.16s",
        },
        request=httpx.Request("POST", "https://llm.example/v1/chat/completions"),
    )
    provider = OpenAICompatibleProvider(provider_settings())

    assert provider._retry_after_seconds(response) == pytest.approx(23.16)


def test_retry_after_prefers_exhausted_request_limit_reset() -> None:
    response = httpx.Response(
        429,
        headers={
            "x-ratelimit-remaining-tokens": "50",
            "x-ratelimit-reset-tokens": "23s",
            "x-ratelimit-remaining-requests": "0",
            "x-ratelimit-reset-requests": "1m2.5s",
        },
        request=httpx.Request("POST", "https://llm.example/v1/chat/completions"),
    )
    provider = OpenAICompatibleProvider(provider_settings())

    assert provider._retry_after_seconds(response) == pytest.approx(62.5)


@pytest.mark.parametrize(
    ("status_code", "error_type"),
    [(429, LLMRateLimitError), (500, LLMProviderError), (503, LLMProviderError)],
)
def test_provider_surfaces_retryable_http_errors(monkeypatch, status_code, error_type) -> None:
    install_fake_client(
        monkeypatch,
        [api_response(status_code, {"error": {"message": "not surfaced"}})],
    )
    provider = OpenAICompatibleProvider(provider_settings())

    with pytest.raises(error_type):
        provider.generate_text("system", "request")
