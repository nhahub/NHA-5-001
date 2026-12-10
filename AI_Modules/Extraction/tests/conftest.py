"""Test isolation fixture ensuring deterministic offline fallback during pytest runs."""

import pytest

from Backend.core.config import settings


@pytest.fixture(autouse=True)
def _disable_default_live_llm(monkeypatch):
    """Prevent accidental live LLM API calls in offline Extraction tests."""
    monkeypatch.setattr(settings, "LLM_ENABLED", False)
