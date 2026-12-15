import pytest
from pydantic import ValidationError

from app.config import Settings


def test_defaults_load_without_env_file():
    s = Settings(_env_file=None)
    assert s.qdrant_url == "http://localhost:6333"
    assert s.retrieval_mode == "hybrid_rerank"


def test_env_vars_override_defaults(monkeypatch):
    monkeypatch.setenv("RETRIEVAL_MODE", "bm25")
    monkeypatch.setenv("ANSWER_MODEL", "some-other-model")
    s = Settings(_env_file=None)
    assert s.retrieval_mode == "bm25"
    assert s.answer_model == "some-other-model"


def test_invalid_retrieval_mode_is_rejected(monkeypatch):
    monkeypatch.setenv("RETRIEVAL_MODE", "magic")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_api_key_is_hidden_when_printed(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-secret-123")
    s = Settings(_env_file=None)
    assert "sk-secret-123" not in repr(s)
    assert s.anthropic_api_key.get_secret_value() == "sk-secret-123"
