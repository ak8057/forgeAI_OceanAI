from typing import Literal

from fastapi import APIRouter, Depends
from pydantic import BaseModel, ConfigDict

from app.core.config import Settings, get_settings
from app.schemas.intake import LLMConnectionDiagnostic, LLMProviderInfo
from app.services.llm_errors import LLMError
from app.services.llm_provider import LLMProvider, get_llm_provider

router = APIRouter(prefix="/llm", tags=["llm"])


class DiagnosticProbe(BaseModel):
    model_config = ConfigDict(extra="forbid")
    status: Literal["ok"]


def _provider_configured(provider: LLMProvider, settings: Settings) -> bool:
    if provider.provider_name in {"mock", "ollama"}:
        return bool(settings.llm_base_url)
    return bool(settings.llm_api_key)


@router.get("/info", response_model=LLMProviderInfo)
def provider_info(
    settings: Settings = Depends(get_settings),
    provider: LLMProvider = Depends(get_llm_provider),
) -> LLMProviderInfo:
    return LLMProviderInfo(
        provider=provider.provider_name,
        model=provider.model_name,
        inference_mode="mock" if provider.provider_name == "mock" else "real",
        configured=_provider_configured(provider, settings),
    )


@router.post("/diagnostics", response_model=LLMConnectionDiagnostic)
def run_diagnostic(
    settings: Settings = Depends(get_settings),
    provider: LLMProvider = Depends(get_llm_provider),
) -> LLMConnectionDiagnostic:
    try:
        _, result = provider.generate_structured(
            DiagnosticProbe,
            "You are a connection diagnostic. Return exactly the required JSON object with status set to 'ok'.",
            "Respond with the diagnostic probe now.",
            retries=settings.llm_max_retries,
        )
        return LLMConnectionDiagnostic(
            provider=provider.provider_name,
            model=provider.model_name,
            connected=True,
            structured_output_supported=True,
            latency_ms=result.latency_ms,
            prompt_tokens=result.prompt_tokens,
            completion_tokens=result.completion_tokens,
            error_code=None,
            error_message=None,
        )
    except LLMError as exc:
        return LLMConnectionDiagnostic(
            provider=provider.provider_name,
            model=provider.model_name,
            connected=False,
            structured_output_supported=False,
            latency_ms=None,
            prompt_tokens=None,
            completion_tokens=None,
            error_code=exc.code,
            error_message=str(exc),
        )
