from __future__ import annotations

import pytest

from app.config import get_settings


@pytest.fixture
def temp_db(tmp_path, monkeypatch):
    """Изолированная SQLite-база с сидами; настройки перечитываются из env."""
    monkeypatch.setenv("SQLITE_PATH", str(tmp_path / "hotel.db"))
    get_settings.cache_clear()

    from app import db

    counts = db.init_db()
    try:
        yield db, counts
    finally:
        get_settings.cache_clear()
