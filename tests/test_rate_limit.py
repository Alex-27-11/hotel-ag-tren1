from __future__ import annotations

import asyncio
import time

import pytest

from app.config import get_settings
from app.rate_limit import SlidingWindowRateLimiter, get_llm_rate_limiter


@pytest.fixture(autouse=True)
def _clear_caches():
    get_settings.cache_clear()
    get_llm_rate_limiter.cache_clear()
    yield
    get_settings.cache_clear()
    get_llm_rate_limiter.cache_clear()


def test_sliding_window_blocks_after_limit():
    limiter = SlidingWindowRateLimiter(max_calls=2, period_seconds=0.2)

    assert limiter.acquire(blocking=False) is True
    assert limiter.acquire(blocking=False) is True
    assert limiter.acquire(blocking=False) is False

    started = time.monotonic()
    assert limiter.acquire() is True
    assert time.monotonic() - started >= 0.1


def test_disabled_limiter_never_blocks():
    limiter = SlidingWindowRateLimiter(max_calls=0, period_seconds=60)

    for _ in range(100):
        assert limiter.acquire(blocking=False) is True


def test_async_acquire_waits_without_blocking_loop():
    limiter = SlidingWindowRateLimiter(max_calls=1, period_seconds=0.15)

    async def scenario() -> None:
        assert await limiter.aacquire(blocking=False) is True
        assert await limiter.aacquire(blocking=False) is False
        started = time.monotonic()
        assert await limiter.aacquire() is True
        assert time.monotonic() - started >= 0.1

    asyncio.run(scenario())


def test_chat_models_share_one_limiter(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("GEMINI_SUPERVISOR_MODEL", "gemini-3.5-flash-lite")
    monkeypatch.setenv("GEMINI_SUBAGENT_MODEL", "gemini-3.1-flash-lite")
    monkeypatch.setenv("LLM_RATE_LIMIT_PER_MINUTE", "7")
    get_settings.cache_clear()
    get_llm_rate_limiter.cache_clear()

    from app.agents import build_chat_model

    supervisor = build_chat_model("supervisor")
    subagent = build_chat_model("subagent")

    assert supervisor.model == "gemini-3.5-flash-lite"
    assert subagent.model == "gemini-3.1-flash-lite"
    assert supervisor.rate_limiter is subagent.rate_limiter
    assert supervisor.rate_limiter is not None
    assert supervisor.rate_limiter.max_calls == 7
