"""Verify that the shipped environment template matches the settings loader."""

import os
from pathlib import Path

import pytest

from Backend.core.config import Settings


EXAMPLE = Path(__file__).resolve().parents[1] / ".env.example"


@pytest.fixture(autouse=True)
def isolate_environment(monkeypatch):
    for name in list(os.environ):
        if name.upper().startswith("EDUVANCE_"):
            monkeypatch.delenv(name)


def test_documented_example_loads():
    # Distinct defaults expose silently ignored entries in the example.
    class DistinctDefaults(Settings):
        PROJECT_NAME: str = "Template was not loaded"
        DATABASE_URL: str = "sqlite:///:memory:"
        DEBUG: bool = False
        MAX_UPLOAD_SIZE_MB: int = 1
        GEMINI_API_KEY: str = "not-loaded"
        GROQ_INFERENCE_TOKEN: str = "not-loaded"
        MISTRAL_API_KEY: str = "not-loaded"
        OPENROUTER_API_KEY: str = "not-loaded"
        OLLAMA_BASE_URL: str = "not-loaded"
        LLM_ENABLED: bool | None = True
        LLM_INFERENCE_POLICY: str = "local_only"

    settings = DistinctDefaults(_env_file=EXAMPLE)
    assert settings.PROJECT_NAME == "Eduvance AI"
    assert settings.ENVIRONMENT == "development"
    assert settings.DEBUG is True
    assert settings.DATABASE_URL == "sqlite:///./Database/eduvance.db"
    assert settings.STORAGE_DIR == "./Backend/storage"
    assert settings.MAX_UPLOAD_SIZE_MB == 50
    assert settings.ACCESS_TOKEN_EXPIRE_MINUTES == 1440
    assert settings.GEMINI_API_KEY == ""
    assert settings.GROQ_INFERENCE_TOKEN == ""
    assert settings.MISTRAL_API_KEY == ""
    assert settings.OPENROUTER_API_KEY == ""
    assert settings.OLLAMA_BASE_URL == ""
    assert settings.LLM_ENABLED is False
    assert settings.LLM_INFERENCE_POLICY == "cloud_with_local_fallback"


def test_environment_overrides_example(monkeypatch):
    monkeypatch.setenv("EDUVANCE_DATABASE_URL", "sqlite:///:memory:")
    monkeypatch.setenv("EDUVANCE_DEBUG", "false")
    monkeypatch.setenv("EDUVANCE_MAX_UPLOAD_SIZE_MB", "12")
    settings = Settings(_env_file=EXAMPLE)
    assert settings.DATABASE_URL == "sqlite:///:memory:"
    assert settings.DEBUG is False
    assert settings.MAX_UPLOAD_SIZE_MB == 12


def test_defaults_without_dotenv():
    settings = Settings(_env_file=None)
    assert settings.MAX_DOCUMENTS_PER_COURSE == 3
    assert settings.MAX_PAGES_TOTAL == 50
    assert settings.MAX_RETRY_COUNT == 2
    assert settings.LLM_ENABLED is False


@pytest.mark.parametrize(
    ("env_var", "value"),
    [
        ("EDUVANCE_GEMINI_API_KEY", "test-gemini-key"),
        ("EDUVANCE_GROQ_INFERENCE_TOKEN", "test-groq-token"),
        ("EDUVANCE_MISTRAL_API_KEY", "test-mistral-key"),
        ("EDUVANCE_OPENROUTER_API_KEY", "test-openrouter-key"),
        ("EDUVANCE_OLLAMA_BASE_URL", "http://localhost:11434/v1"),
    ],
)
def test_llm_auto_enables_when_any_provider_configured(monkeypatch, env_var, value):
    monkeypatch.setenv(env_var, value)
    settings = Settings(_env_file=None)
    assert settings.LLM_ENABLED is True


def test_llm_enabled_explicit_override(monkeypatch):
    monkeypatch.setenv("EDUVANCE_GEMINI_API_KEY", "test-gemini-key")
    monkeypatch.setenv("EDUVANCE_LLM_ENABLED", "false")
    disabled_settings = Settings(_env_file=None)
    assert disabled_settings.LLM_ENABLED is False

    monkeypatch.delenv("EDUVANCE_GEMINI_API_KEY")
    monkeypatch.setenv("EDUVANCE_LLM_ENABLED", "true")
    enabled_settings = Settings(_env_file=None)
    assert enabled_settings.LLM_ENABLED is True


def test_no_groq_api_key_variable_used():
    example_text = EXAMPLE.read_text(encoding="utf-8")
    assert "GROQ_API_KEY" not in example_text
    assert "EDUVANCE_GROQ_INFERENCE_TOKEN" in example_text


def test_invalid_inference_policy_raises():
    with pytest.raises(ValueError, match="EDUVANCE_LLM_INFERENCE_POLICY"):
        Settings(_env_file=None, LLM_INFERENCE_POLICY="invalid_mode")
    assert not hasattr(Settings(_env_file=None), "GROQ_API_KEY")
