"""Опциональная трассировка прогонов агента в Langfuse.

Langfuse не входит в обязательные зависимости: если пакета нет или ключи не
заданы, ``tracing_callbacks()`` возвращает пустой список, и приложение работает
как обычно. Langfuse 5.x читает ключи из окружения, поэтому значения из
``.env`` (их видит только pydantic-settings) переносятся в ``os.environ``;
уже выставленные переменные процесса имеют приоритет.
"""

from __future__ import annotations

import logging
import os
from typing import Any

from app.config import Settings, get_settings

logger = logging.getLogger(__name__)

ENV_PUBLIC_KEY = "LANGFUSE_PUBLIC_KEY"
ENV_SECRET_KEY = "LANGFUSE_SECRET_KEY"
ENV_BASE_URL = "LANGFUSE_BASE_URL"

_warned_missing_package = False


def _export_settings(settings: Settings) -> None:
    """Пробрасывает ключи из настроек в окружение, которое читает SDK."""
    os.environ.setdefault(ENV_PUBLIC_KEY, settings.langfuse_public_key)
    os.environ.setdefault(ENV_SECRET_KEY, settings.langfuse_secret_key)
    if settings.langfuse_base_url:
        os.environ.setdefault(ENV_BASE_URL, settings.langfuse_base_url)


def tracing_callbacks() -> list[Any]:
    """Возвращает LangChain-колбэки Langfuse или пустой список, если трассировка выключена.

    Никогда не выбрасывает исключений: наблюдаемость не должна ломать ответ гостю.
    """
    global _warned_missing_package
    settings = get_settings()
    if not settings.tracing_enabled:
        return []

    try:
        from langfuse.langchain import CallbackHandler
    except ImportError:
        if not _warned_missing_package:
            logger.warning(
                "LANGFUSE_* заданы, но пакет langfuse не установлен — трассировка выключена. "
                "Установить: pip install langfuse"
            )
            _warned_missing_package = True
        return []

    _export_settings(settings)
    try:
        return [CallbackHandler()]
    except Exception:  # noqa: BLE001 - трассировка не должна ронять запрос
        logger.warning("Не удалось создать Langfuse CallbackHandler", exc_info=True)
        return []


__all__ = ["tracing_callbacks"]
