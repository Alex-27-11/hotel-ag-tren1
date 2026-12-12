"""Лимиты внешних API: LLM, Gemini Embedding 1 и Decision 1.

Лимитеры живут в процессе и считают скользящее окно. Для Embedding 1 и Decision 1
важны не только запросы в минуту, но и токены в минуту и запросы в день:
бесплатные квоты Gemini считаются по модели, а один ingest или реранк тратит
несколько тысяч токенов.
"""

from __future__ import annotations

import asyncio
import math
import threading
import time
from collections import deque
from functools import lru_cache

from langchain_core.rate_limiters import BaseRateLimiter

from app.config import get_settings

# Дольше этого не ждём: дневную квоту бессмысленно блокировать на часы,
# лучше вернуть понятную ошибку и откатиться на другой режим поиска.
MAX_BLOCKING_WAIT_SECONDS = 300.0


class RateLimitExceeded(RuntimeError):
    """Квота исчерпана так, что ждать в рамках запроса бессмысленно."""

    def __init__(self, retry_after: float, message: str = "") -> None:
        self.retry_after = retry_after
        super().__init__(message or f"Квота исчерпана, повторите через {retry_after:.0f} с")


def estimate_tokens(text: str) -> int:
    """Консервативная оценка токенов без отдельного вызова tokenizer.

    Для русского текста Gemini тратит примерно один токен на 2–3 символа.
    Делим на 2, чтобы не превысить TPM из-за недооценки.
    """
    return max(1, math.ceil(len(text) / 2))


class TokenWindowRateLimiter:
    """Скользящие окна по запросам, токенам и суткам.

    * ``rpm`` — запросов в минуту;
    * ``tpm`` — токенов в минуту;
    * ``rpd`` — запросов в сутки;
    * ``0`` — соответствующий лимит выключен.

    Метод ``acquire`` блокируется на минутных лимитах и выбрасывает
    ``RateLimitExceeded``, если ждать дольше ``max_wait`` (дневная квота).
    """

    def __init__(
        self,
        rpm: int = 0,
        tpm: int = 0,
        rpd: int = 0,
        *,
        period_seconds: float = 60.0,
        day_seconds: float = 86400.0,
        max_wait: float = MAX_BLOCKING_WAIT_SECONDS,
    ) -> None:
        self.rpm = max(0, rpm)
        self.tpm = max(0, tpm)
        self.rpd = max(0, rpd)
        self.period_seconds = period_seconds
        self.day_seconds = day_seconds
        self.max_wait = max_wait
        self._minute: deque[tuple[float, int]] = deque()
        self._day: deque[tuple[float, int]] = deque()
        self._lock = threading.Lock()

    @property
    def enabled(self) -> bool:
        return any((self.rpm, self.tpm, self.rpd))

    def _prune(self, now: float) -> None:
        minute_cutoff = now - self.period_seconds
        while self._minute and self._minute[0][0] <= minute_cutoff:
            self._minute.popleft()
        day_cutoff = now - self.day_seconds
        while self._day and self._day[0][0] <= day_cutoff:
            self._day.popleft()

    def _wait_time(self, now: float, tokens: int) -> float:
        if self.tpm and tokens > self.tpm:
            raise RateLimitExceeded(
                self.period_seconds,
                f"Один запрос ({tokens} токенов) больше минутного лимита {self.tpm}",
            )
        waits = [0.0]
        if self.rpm and len(self._minute) >= self.rpm:
            waits.append(self._minute[0][0] + self.period_seconds - now)
        if self.tpm:
            minute_tokens = sum(item[1] for item in self._minute)
            if minute_tokens + tokens > self.tpm:
                need = minute_tokens + tokens - self.tpm
                accumulated = 0
                for timestamp, item_tokens in self._minute:
                    accumulated += item_tokens
                    if accumulated >= need:
                        waits.append(timestamp + self.period_seconds - now)
                        break
        if self.rpd and len(self._day) >= self.rpd:
            waits.append(self._day[0][0] + self.day_seconds - now)
        return max(0.0, max(waits))

    def acquire(self, tokens: int = 1, *, blocking: bool = True) -> bool:
        """Занимает квоту. ``blocking=False`` сразу вернёт False при лимите."""
        if not self.enabled:
            return True
        tokens = max(1, int(tokens))
        while True:
            with self._lock:
                now = time.monotonic()
                self._prune(now)
                wait = self._wait_time(now, tokens)
                if wait <= 0:
                    self._minute.append((now, tokens))
                    self._day.append((now, tokens))
                    return True
                if not blocking:
                    return False
                if wait > self.max_wait:
                    raise RateLimitExceeded(wait)
            # Спим без лока: status() и другие потоки не должны ждать минуту.
            time.sleep(min(wait, 1.0))

    def status(self) -> dict[str, int]:
        with self._lock:
            now = time.monotonic()
            self._prune(now)
            return {
                "rpm": self.rpm,
                "tpm": self.tpm,
                "rpd": self.rpd,
                "minute_requests": len(self._minute),
                "minute_tokens": sum(item[1] for item in self._minute),
                "day_requests": len(self._day),
            }


class SlidingWindowRateLimiter(BaseRateLimiter):
    """Строгое скользящее окно: не более ``max_calls`` вызовов за ``period_seconds``.

    В отличие от токен-бакета, окно не «сбрасывается» целиком: следующий запрос
    ждёт, пока из окна не выйдет самый старый вызов. Это даёт гарантию «не более
    N запросов за любые 60 секунд», а не только в среднем.

    Класс потокобезопасен и подходит для sync- и async-контекста LangChain.
    """

    def __init__(self, max_calls: int, period_seconds: float = 60.0) -> None:
        self.max_calls = max_calls
        self.period_seconds = period_seconds
        self._timestamps: deque[float] = deque()
        self._lock = threading.Lock()

    @property
    def enabled(self) -> bool:
        return self.max_calls > 0

    def _try_acquire(self) -> float:
        """Пробует занять слот.

        Возвращает ``0`` при успехе или число секунд, которые нужно подождать.
        """
        if not self.enabled:
            return 0.0

        now = time.monotonic()
        with self._lock:
            cutoff = now - self.period_seconds
            while self._timestamps and self._timestamps[0] <= cutoff:
                self._timestamps.popleft()
            if len(self._timestamps) < self.max_calls:
                self._timestamps.append(now)
                return 0.0
            return max(0.0, self._timestamps[0] + self.period_seconds - now)

    def acquire(self, *, blocking: bool = True) -> bool:
        """Занимает слот, при необходимости блокируя текущий поток."""
        while True:
            wait = self._try_acquire()
            if wait <= 0:
                return True
            if not blocking:
                return False
            time.sleep(wait)

    async def aacquire(self, *, blocking: bool = True) -> bool:
        """Async-версия ``acquire``: ждёт через ``asyncio.sleep``, не блокируя loop."""
        while True:
            wait = self._try_acquire()
            if wait <= 0:
                return True
            if not blocking:
                return False
            await asyncio.sleep(wait)


@lru_cache(maxsize=1)
def get_llm_rate_limiter() -> SlidingWindowRateLimiter:
    """Единственный лимитер на процесс (кэшируется вместе с настройками)."""
    return SlidingWindowRateLimiter(get_settings().llm_rate_limit_per_minute)


@lru_cache(maxsize=1)
def get_embedding_rate_limiter() -> TokenWindowRateLimiter:
    """Gemini Embedding 1: 100 RPM / 30k TPM / 1k RPD (Free Tier)."""
    settings = get_settings()
    return TokenWindowRateLimiter(
        rpm=settings.embedding_rpm,
        tpm=settings.embedding_tpm,
        rpd=settings.embedding_rpd,
    )


@lru_cache(maxsize=1)
def get_rerank_rate_limiter() -> TokenWindowRateLimiter:
    """Gemini Decision 1: 200 RPM / 50k TPM / 10k RPD (Free Tier)."""
    settings = get_settings()
    return TokenWindowRateLimiter(
        rpm=settings.rerank_rpm,
        tpm=settings.rerank_tpm,
        rpd=settings.rerank_rpd,
    )


__all__ = [
    "RateLimitExceeded",
    "SlidingWindowRateLimiter",
    "TokenWindowRateLimiter",
    "estimate_tokens",
    "get_embedding_rate_limiter",
    "get_llm_rate_limiter",
    "get_rerank_rate_limiter",
]
