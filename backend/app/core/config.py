from functools import lru_cache
from pathlib import Path

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "ForgeAI API"
    app_version: str = "0.1.0"
    api_prefix: str = "/api"
    frontend_origins: str = "http://localhost:5173,http://127.0.0.1:5173"
    database_url: str = "sqlite:///./forgeai.db"
    log_level: str = "INFO"
    document_storage_dir: Path = Path("storage/documents")
    chroma_persist_dir: Path = Path("storage/chroma")
    max_upload_size_mb: int = Field(default=20, ge=1, le=500)
    chunk_size: int = Field(default=1000, ge=1)
    chunk_overlap: int = Field(default=150, ge=0)
    embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    llm_provider: str = "groq"
    llm_base_url: str = "https://api.groq.com/openai/v1"
    llm_model: str = "openai/gpt-oss-120b"
    llm_api_key: str | None = None
    llm_timeout: float = Field(default=60, gt=0, le=300)
    llm_max_output_tokens: int = Field(default=4096, ge=128, le=32768)
    llm_max_retries: int = Field(default=2, ge=0, le=5)
    llm_retry_delay_seconds: float = Field(default=0.5, ge=0, le=10)
    llm_max_retry_wait_seconds: float = Field(default=10, ge=0, le=60)
    requirements_storage_dir: Path = Path("storage/requirements")
    intake_chunks_per_document: int = Field(default=3, ge=1, le=10)
    intake_max_context_chars: int = Field(default=12000, ge=1000, le=100000)
    evaluation_max_context_chars: int = Field(default=30000, ge=1000, le=100000)
    evaluation_chunks_per_document: int = Field(default=30, ge=1, le=200)

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    @model_validator(mode="after")
    def validate_chunk_settings(self) -> "Settings":
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        if self.llm_provider not in {"groq", "openai-compatible", "ollama", "mock"}:
            raise ValueError("llm_provider must be groq, openai-compatible, ollama, or mock")
        if self.llm_provider == "groq" and not self.llm_base_url.startswith("https://"):
            raise ValueError("Groq requires an HTTPS base URL")
        self.llm_base_url = self.llm_base_url.rstrip("/")
        return self

    @property
    def cors_origins(self) -> list[str]:
        return [origin.strip() for origin in self.frontend_origins.split(",") if origin.strip()]

    @property
    def max_upload_size_bytes(self) -> int:
        return self.max_upload_size_mb * 1024 * 1024


@lru_cache
def get_settings() -> Settings:
    return Settings()
