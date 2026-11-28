class LLMError(Exception):
    code = "llm_error"


class LLMConfigurationError(LLMError):
    code = "llm_not_configured"


class LLMProviderError(LLMError):
    code = "llm_provider_error"


class LLMRateLimitError(LLMProviderError):
    code = "llm_rate_limited"


class LLMOutputError(LLMError):
    code = "llm_invalid_output"
