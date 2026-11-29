import json
import logging
import re
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from functools import lru_cache
from typing import Any, Callable, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from app.core.config import Settings, get_settings
from app.services.llm_errors import (
    LLMConfigurationError,
    LLMOutputError,
    LLMProviderError,
    LLMRateLimitError,
)

logger = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)


@dataclass(frozen=True)
class LLMResult:
    content: str
    provider: str
    model: str
    latency_ms: float
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


class LLMProvider(ABC):
    provider_name: str
    model_name: str

    @abstractmethod
    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        response_format: dict[str, Any] | None = None,
        max_output_tokens: int | None = None,
    ) -> LLMResult:
        raise NotImplementedError

    def generate_text(self, system_prompt: str, user_prompt: str) -> LLMResult:
        return self.complete(system_prompt, user_prompt)

    def generate_structured(
        self,
        schema: type[T],
        system_prompt: str,
        user_prompt: str,
        retries: int = 1,
        validate_result: Callable[[T], T] | None = None,
        normalize_payload: Callable[[Any], Any] | None = None,
        max_output_tokens: int | None = None,
    ) -> tuple[T, LLMResult]:
        schema_name = re.sub(r"[^a-zA-Z0-9_-]", "_", schema.__name__)[:64]
        response_format = {
            "type": "json_schema",
            "json_schema": {
                "name": schema_name,
                "strict": True,
                "schema": schema.model_json_schema(),
            },
        }
        correction = ""
        last_error: Exception | None = None
        for attempt in range(retries + 1):
            if max_output_tokens is None:
                result = self.complete(
                    system_prompt,
                    f"{user_prompt}{correction}",
                    response_format=response_format,
                )
            else:
                result = self.complete(
                    system_prompt,
                    f"{user_prompt}{correction}",
                    response_format=response_format,
                    max_output_tokens=max_output_tokens,
                )
            try:
                data = json.loads(result.content)
                if normalize_payload:
                    data = normalize_payload(data)
                parsed = schema.model_validate(data)
                return (validate_result(parsed) if validate_result else parsed), result
            except (json.JSONDecodeError, ValidationError, ValueError) as exc:
                last_error = exc
                if attempt < retries:
                    correction = (
                        "\n\nYour previous response did not satisfy the required schema. "
                        "Correct the schema and semantic validation errors and return only a valid JSON object matching the schema."
                    )
                    logger.warning(
                        "Structured generation validation failed",
                        extra={
                            "provider": self.provider_name,
                            "model": self.model_name,
                            "schema": schema_name,
                            "attempt": attempt + 1,
                        },
                    )
        raise LLMOutputError(f"The model could not produce valid {schema.__name__} output.") from last_error


class OpenAICompatibleProvider(LLMProvider):
    def __init__(
        self,
        settings: Settings,
        provider_name: str = "openai-compatible",
        require_api_key: bool = True,
        ollama_json_mode: bool = False,
    ) -> None:
        self.provider_name = provider_name
        self.model_name = settings.llm_model
        self.base_url = settings.llm_base_url.rstrip("/")
        self.api_key = settings.llm_api_key
        self.timeout = settings.llm_timeout
        self.max_output_tokens = settings.llm_max_output_tokens
        self.max_retries = settings.llm_max_retries
        self.retry_delay = settings.llm_retry_delay_seconds
        self.max_retry_wait = settings.llm_max_retry_wait_seconds
        self.require_api_key = require_api_key
        self.ollama_json_mode = ollama_json_mode

    def _headers(self) -> dict[str, str]:
        if self.require_api_key and not self.api_key:
            raise LLMConfigurationError(
                f"LLM_API_KEY is required for the configured {self.provider_name} provider."
            )
        headers = {"Accept": "application/json", "Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _retry_after_seconds(self, response: httpx.Response) -> float | None:
        value = response.headers.get("Retry-After")
        if value:
            try:
                return max(0.0, float(value))
            except ValueError:
                try:
                    target = parsedate_to_datetime(value)
                    if target.tzinfo is None:
                        target = target.replace(tzinfo=timezone.utc)
                    return max(0.0, (target - datetime.now(timezone.utc)).total_seconds())
                except (TypeError, ValueError, OverflowError):
                    pass

        for limit in ("tokens", "requests"):
            remaining = response.headers.get(f"x-ratelimit-remaining-{limit}")
            reset = response.headers.get(f"x-ratelimit-reset-{limit}")
            if remaining is None or reset is None:
                continue
            try:
                exhausted = float(remaining) <= 0
            except ValueError:
                continue
            if exhausted:
                return self._parse_provider_duration(reset)

        for limit in ("tokens", "requests"):
            reset = response.headers.get(f"x-ratelimit-reset-{limit}")
            if reset is not None:
                delay = self._parse_provider_duration(reset)
                if delay is not None:
                    return delay
        return None

    @staticmethod
    def _parse_provider_duration(value: str) -> float | None:
        try:
            return max(0.0, float(value))
        except ValueError:
            matches = list(re.finditer(r"(\d+(?:\.\d+)?)(ms|h|m|s)", value.strip()))
            if not matches or "".join(match.group(0) for match in matches) != value.strip():
                return None
            factors = {"ms": 0.001, "s": 1.0, "m": 60.0, "h": 3600.0}
            return sum(float(match.group(1)) * factors[match.group(2)] for match in matches)

    def _post(self, payload: dict[str, Any]) -> tuple[httpx.Response, float]:
        headers = self._headers()
        endpoint = f"{self.base_url}/chat/completions"
        for attempt in range(self.max_retries + 1):
            started_at = time.perf_counter()
            try:
                with httpx.Client(timeout=httpx.Timeout(self.timeout)) as client:
                    response = client.post(endpoint, headers=headers, json=payload)
                elapsed_ms = (time.perf_counter() - started_at) * 1000
            except httpx.TimeoutException as exc:
                elapsed_ms = (time.perf_counter() - started_at) * 1000
                if attempt >= self.max_retries:
                    logger.warning(
                        "LLM request timed out",
                        extra={"provider": self.provider_name, "model": self.model_name, "latency_ms": round(elapsed_ms, 2)},
                    )
                    raise LLMProviderError("The LLM provider request timed out.") from exc
                self._sleep(attempt)
                continue
            except httpx.RequestError as exc:
                if attempt >= self.max_retries:
                    logger.warning(
                        "LLM provider request failed",
                        extra={"provider": self.provider_name, "model": self.model_name, "error_type": type(exc).__name__},
                    )
                    raise LLMProviderError("Could not connect to the configured LLM provider.") from exc
                self._sleep(attempt)
                continue

            if response.status_code in {429, 500, 503}:
                if attempt < self.max_retries:
                    retry_after = self._retry_after_seconds(response)
                    self._sleep(attempt, retry_after)
                    continue
                provider_error_code = None
                provider_error_type = None
                try:
                    provider_error = response.json().get("error", {})
                    if isinstance(provider_error, dict):
                        provider_error_code = provider_error.get("code")
                        provider_error_type = provider_error.get("type")
                except (ValueError, AttributeError):
                    pass
                logger.warning(
                    "LLM provider returned a retryable error",
                    extra={
                        "provider": self.provider_name,
                        "model": self.model_name,
                        "status_code": response.status_code,
                        "latency_ms": round(elapsed_ms, 2),
                        "provider_error_code": provider_error_code,
                        "provider_error_type": provider_error_type,
                        "retry_after_seconds": self._retry_after_seconds(response),
                        "remaining_tokens": response.headers.get("x-ratelimit-remaining-tokens"),
                        "token_reset": response.headers.get("x-ratelimit-reset-tokens"),
                    },
                )
                if response.status_code == 429:
                    raise LLMRateLimitError("The LLM provider rate limit was reached.")
                raise LLMProviderError(f"The LLM provider is temporarily unavailable (HTTP {response.status_code}).")

            if (
                response.status_code == 400
                and (payload.get("response_format") or {}).get("type") == "json_schema"
                and self._json_schema_unsupported(response)
            ):
                return response, elapsed_ms

            if response.is_error:
                error_code = None
                error_type = None
                generated_case_count = None
                try:
                    provider_error = response.json().get("error", {})
                    if isinstance(provider_error, dict):
                        error_code = provider_error.get("code")
                        error_type = provider_error.get("type")
                        failed_generation = provider_error.get("failed_generation")
                        if isinstance(failed_generation, str):
                            try:
                                generated_payload = json.loads(failed_generation)
                            except json.JSONDecodeError:
                                generated_payload = None
                            if isinstance(generated_payload, dict) and isinstance(
                                generated_payload.get("cases"), list
                            ):
                                generated_case_count = len(generated_payload["cases"])
                except (ValueError, AttributeError):
                    pass
                logger.warning(
                    "LLM provider rejected a request",
                    extra={
                        "provider": self.provider_name,
                        "model": self.model_name,
                        "status_code": response.status_code,
                        "latency_ms": round(elapsed_ms, 2),
                        "provider_error_code": error_code,
                        "provider_error_type": error_type,
                        "generated_case_count": generated_case_count,
                    },
                )
                raise LLMProviderError(f"The LLM provider rejected the request (HTTP {response.status_code}).")
            return response, elapsed_ms
        raise LLMProviderError("The LLM provider retry budget was exhausted.")

    def _sleep(self, attempt: int, retry_after: float | None = None) -> None:
        delay = min(self.retry_delay * (2**attempt), self.max_retry_wait)
        if retry_after is not None:
            delay = min(max(delay, retry_after), self.max_retry_wait)
        if delay:
            time.sleep(delay)

    @staticmethod
    def _json_schema_unsupported(response: httpx.Response) -> bool:
        try:
            message = response.json().get("error", {}).get("message", "").lower()
        except (ValueError, AttributeError):
            return False
        return "response_format" in message or "json_schema" in message or "json schema" in message

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        response_format: dict[str, Any] | None = None,
        max_output_tokens: int | None = None,
    ) -> LLMResult:
        format_was_requested = response_format is not None
        requested_format = response_format
        if self.ollama_json_mode and response_format is not None:
            requested_format = {"type": "json_object"}
        payload: dict[str, Any] = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.2,
            "max_completion_tokens": max_output_tokens or self.max_output_tokens,
        }
        if requested_format:
            payload["response_format"] = requested_format

        response, latency_ms = self._post(payload)
        if (
            format_was_requested
            and not self.ollama_json_mode
            and requested_format
            and requested_format.get("type") == "json_schema"
            and response.status_code == 400
            and self._json_schema_unsupported(response)
        ):
            payload["response_format"] = {"type": "json_object"}
            response, latency_ms = self._post(payload)
        try:
            body = response.json()
            choice = body["choices"][0]["message"]
            content = choice.get("content")
            if isinstance(content, list):
                content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
            if not isinstance(content, str) or not content.strip():
                raise ValueError("No textual message content was returned.")
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise LLMProviderError("The LLM provider returned an incomplete response.") from exc

        usage = body.get("usage") or {}
        logger.info(
            "LLM completion received",
            extra={
                "provider": self.provider_name,
                "model": self.model_name,
                "latency_ms": round(latency_ms, 2),
                "prompt_tokens": usage.get("prompt_tokens"),
                "completion_tokens": usage.get("completion_tokens"),
                "structured_output_requested": format_was_requested,
            },
        )
        return LLMResult(
            content=content,
            provider=self.provider_name,
            model=self.model_name,
            latency_ms=latency_ms,
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
        )


class GroqProvider(OpenAICompatibleProvider):
    def __init__(self, settings: Settings) -> None:
        super().__init__(settings, provider_name="groq", require_api_key=True)


class OllamaProvider(OpenAICompatibleProvider):
    def __init__(self, settings: Settings) -> None:
        super().__init__(settings, provider_name="ollama", require_api_key=False, ollama_json_mode=True)


@lru_cache
def get_llm_provider() -> LLMProvider:
    settings = get_settings()
    if settings.llm_provider == "groq":
        return GroqProvider(settings)
    if settings.llm_provider == "ollama":
        return OllamaProvider(settings)
    if settings.llm_provider == "openai-compatible":
        return OpenAICompatibleProvider(settings)
    if settings.llm_provider == "mock":
        from app.services.mock_llm import MockLLMProvider

        return MockLLMProvider()
    raise LLMConfigurationError("No LLM provider is configured.")
