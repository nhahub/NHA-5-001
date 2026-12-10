"""
Eduvance AI - Application Configuration (Pydantic Settings v2)

Loads environment variables from .env file with sensible defaults
for local SQLite development. Copy Backend/.env.example to the repository
root as .env and run commands from that root. Set EDUVANCE_DATABASE_URL
to select a database; process environment variables override .env values.

Reference: WBS 2.1 Section 3 (Technology Stack Selection)
Owner: Member 1 (Project Manager & Backend/Deployment Engineer)
"""

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings
from pathlib import Path
from typing import Literal


class Settings(BaseSettings):
    """Central application configuration derived from environment variables."""

    # ── Project Metadata ──────────────────────────────────────────────
    PROJECT_NAME: str = "Eduvance AI"
    ENVIRONMENT: str = "development"
    DEBUG: bool = True
    API_V1_STR: str = "/api/v1"

    # ── Database Configuration ────────────────────────────────────────
    # Default: SQLite for zero-setup local development
    # Production: postgresql+psycopg2://user:pass@host:5432/eduvance_db
    DATABASE_URL: str = "sqlite:///./Database/eduvance.db"

    # ── Local File Storage ────────────────────────────────────────────
    STORAGE_DIR: str = "./Backend/storage"
    MAX_UPLOAD_SIZE_MB: int = Field(default=50, ge=1)

    # ── Security & JWT Authentication ─────────────────────────────────
    SECRET_KEY: str = ""
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 1440  # 24 hours

    # ── Platform Scope Limits (from WBS 1.2 Proposal) ─────────────────
    MAX_DOCUMENTS_PER_COURSE: int = Field(default=3, ge=1, le=3)
    MAX_PAGES_TOTAL: int = Field(default=50, ge=1, le=50)
    PASSING_SCORE_PERCENTAGE: int = 70
    MAX_RETRY_COUNT: int = 2

    # ── Multi-LLM Configuration (Zero-cost providers) ─────────────────
    GEMINI_API_KEY: str = ""
    GROQ_INFERENCE_TOKEN: str = ""
    MISTRAL_API_KEY: str = ""
    OPENROUTER_API_KEY: str = ""
    OPENROUTER_MODEL: str = "nvidia/nemotron-3.5-super-vl:free"
    LLM_PROVIDER: Literal["auto", "gemini", "groq", "openrouter", "mistral", "ollama"] = "auto"
    OLLAMA_BASE_URL: str = ""
    OLLAMA_MODEL: str = Field(default="qwen2.5:7b", min_length=1, max_length=200)
    OLLAMA_NUM_CTX: int = Field(default=4096, ge=2048, le=32768)
    OLLAMA_KEEP_ALIVE: int = Field(default=0, ge=0, le=3600)
    LLM_ENABLED: bool | None = None
    LLM_INFERENCE_POLICY: str = "cloud_with_local_fallback"
    COURSE_GRAPH_TIMEOUT_SECONDS: int = Field(default=600, ge=30, le=600)

    @field_validator("LLM_ENABLED", mode="before")
    @classmethod
    def _parse_empty_llm_enabled(cls, value: object) -> object:
        """Treat empty string from .env templates as unset for auto-resolution."""
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("LLM_INFERENCE_POLICY", mode="before")
    @classmethod
    def _validate_inference_policy(cls, value: object) -> str:
        """Validate supported inference routing policies."""
        if value is None or (isinstance(value, str) and not value.strip()):
            return "cloud_with_local_fallback"
        normalized = str(value).strip().lower()
        allowed = {"cloud_only", "cloud_with_local_fallback", "local_only"}
        if normalized not in allowed:
            raise ValueError(
                f"Unsupported EDUVANCE_LLM_INFERENCE_POLICY '{value}'. "
                f"Expected one of: {sorted(allowed)}"
            )
        return normalized

    @model_validator(mode="after")
    def _auto_resolve_llm_enabled(self) -> "Settings":
        """Auto-enable LLM mode when any provider credential or Ollama URL is configured."""
        if self.LLM_ENABLED is None:
            self.LLM_ENABLED = any(
                bool(val.strip())
                for val in (
                    self.GEMINI_API_KEY,
                    self.GROQ_INFERENCE_TOKEN,
                    self.MISTRAL_API_KEY,
                    self.OPENROUTER_API_KEY,
                    self.OLLAMA_BASE_URL,
                )
            )
        return self

    @property
    def storage_path(self) -> Path:
        """Return resolved absolute path to the storage directory."""
        return Path(self.STORAGE_DIR).resolve()

    model_config = {
        "env_prefix": "EDUVANCE_",
        "env_file": ".env",
        "env_file_encoding": "utf-8",
        "case_sensitive": True,
    }


# Singleton instance used across the application
settings = Settings()
