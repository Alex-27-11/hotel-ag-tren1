from __future__ import annotations

import pytest

from app.config import BASE_DIR, Settings, get_settings


@pytest.fixture(autouse=True)
def _clear_settings_cache():
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def test_relative_paths_resolve_from_project_root(monkeypatch):
    monkeypatch.setenv("SQLITE_PATH", "data/custom.db")
    monkeypatch.setenv("CHECKPOINT_PATH", "data/custom-checkpoints.db")

    settings = Settings()
    assert settings.sqlite_path == BASE_DIR / "data" / "custom.db"
    assert settings.checkpoint_path == BASE_DIR / "data" / "custom-checkpoints.db"


def test_absolute_paths_are_kept(tmp_path):
    db_path = tmp_path / "absolute.db"
    settings = Settings(_env_file=None, SQLITE_PATH=str(db_path))
    assert settings.sqlite_path == db_path


def test_gemini_key_aliases(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "google-key")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    assert Settings().gemini_api_key == "google-key"

    monkeypatch.setenv("GEMINI_API_KEY", "gemini-key")
    assert Settings().gemini_api_key == "gemini-key"


def test_validate_llm_requires_key(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setenv("GOOGLE_API_KEY", "")
    settings = Settings()
    with pytest.raises(RuntimeError, match="API-ключ"):
        settings.validate_llm()


def test_default_models_and_llm_rate_limit(monkeypatch):
    for name in ("GEMINI_SUPERVISOR_MODEL", "GEMINI_SUBAGENT_MODEL", "LLM_RATE_LIMIT_PER_MINUTE"):
        monkeypatch.delenv(name, raising=False)

    settings = Settings(_env_file=None)
    assert settings.supervisor_model == "gemini-3.5-flash-lite"
    assert settings.subagent_model == "gemini-3.1-flash-lite"
    assert settings.llm_rate_limit_per_minute == 14
    assert settings.embedding_rpm == 100
    assert settings.embedding_tpm == 30000
    assert settings.embedding_rpd == 1000
    assert settings.rerank_rpm == 200
    assert settings.rerank_tpm == 50000
    assert settings.rerank_rpd == 10000


def test_orchestrator_modes(monkeypatch):
    monkeypatch.setenv("AGENT_ORCHESTRATOR", "manual")
    assert Settings().is_supervisor_mode is False
    monkeypatch.setenv("AGENT_ORCHESTRATOR", "supervisor")
    assert Settings().is_supervisor_mode is True


def test_admin_disabled_by_default(monkeypatch):
    monkeypatch.setenv("ADMIN_TOKEN", "")
    assert Settings().admin_token == ""
