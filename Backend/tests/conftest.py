"""Shared Backend test configuration preventing accidental live network LLM calls."""

import os

import pytest

from Backend.core.config import settings


@pytest.fixture(scope="module")
def migrated_demo_engine(tmp_path_factory):
    """Test deployment against a migrated snapshot, never the user's working DB."""
    from pathlib import Path
    from alembic import command
    from alembic.config import Config
    from sqlalchemy import create_engine
    from Backend.core.persistence_contracts import create_sqlite_backup

    root = Path(__file__).resolve().parents[2]
    source = root / "Database" / "eduvance.db"
    if not source.is_file():
        pytest.skip("Local demo data is unavailable")
    snapshot = create_sqlite_backup(source, tmp_path_factory.mktemp("demo-migration"))
    engine = create_engine(f"sqlite:///{snapshot.as_posix()}",
                           connect_args={"check_same_thread": False})
    try:
        config = Config(str(root / "alembic.ini"))
        with engine.begin() as connection:
            config.attributes["connection"] = connection
            command.upgrade(config, "head")
        yield engine
    finally:
        engine.dispose()


@pytest.fixture(autouse=True)
def _disable_default_live_llm(monkeypatch):
    """Ensure offline deterministic fallbacks run by default unless tests mock or opt in."""
    monkeypatch.setattr(settings, "LLM_ENABLED", False)
    for env_var in (
        "EDUVANCE_GEMINI_API_KEY",
        "EDUVANCE_GROQ_INFERENCE_TOKEN",
        "EDUVANCE_MISTRAL_API_KEY",
        "EDUVANCE_OPENROUTER_API_KEY",
        "EDUVANCE_OLLAMA_BASE_URL",
        "EDUVANCE_LLM_ENABLED",
    ):
        monkeypatch.delenv(env_var, raising=False)
