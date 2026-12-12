from __future__ import annotations

import pytest

from app import rate_limit
from app.config import get_settings
from app.rate_limit import RateLimitExceeded, TokenWindowRateLimiter, estimate_tokens


def test_estimate_tokens_is_conservative():
    assert estimate_tokens("") == 1
    assert estimate_tokens("abcdef") == 3
    assert estimate_tokens("привет") == 3


def test_rpm_limit_is_strict():
    limiter = TokenWindowRateLimiter(rpm=2, tpm=0, rpd=0)

    assert limiter.acquire(1)
    assert limiter.acquire(1)
    assert limiter.acquire(1, blocking=False) is False


def test_tpm_limit_counts_tokens():
    limiter = TokenWindowRateLimiter(rpm=100, tpm=20, rpd=0)

    assert limiter.acquire(12)
    assert limiter.acquire(12, blocking=False) is False
    assert limiter.status()["minute_tokens"] == 12


def test_single_request_larger_than_tpm_is_rejected():
    limiter = TokenWindowRateLimiter(rpm=100, tpm=10, rpd=0)

    with pytest.raises(RateLimitExceeded, match="больше минутного лимита"):
        limiter.acquire(11)


def test_daily_limit_raises_instead_of_sleeping_for_hours():
    limiter = TokenWindowRateLimiter(rpm=100, tpm=1000, rpd=1)

    assert limiter.acquire(10)
    with pytest.raises(RateLimitExceeded):
        limiter.acquire(10)


def test_embedding_limiter_reads_settings(monkeypatch):
    monkeypatch.setenv("EMBEDDING_RPM", "7")
    monkeypatch.setenv("EMBEDDING_TPM", "1234")
    monkeypatch.setenv("EMBEDDING_RPD", "99")
    get_settings.cache_clear()
    rate_limit.get_embedding_rate_limiter.cache_clear()
    try:
        limiter = rate_limit.get_embedding_rate_limiter()
        assert limiter.status()["rpm"] == 7
        assert limiter.status()["tpm"] == 1234
        assert limiter.status()["rpd"] == 99
    finally:
        rate_limit.get_embedding_rate_limiter.cache_clear()
        get_settings.cache_clear()
