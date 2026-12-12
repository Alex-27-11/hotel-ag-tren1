"""Проверка доступных моделей Gemini для текущего API-ключа.

Запуск:
    python -m scripts.check_models
    python -m scripts.check_models --chat "Привет"   # реальный запрос к модели
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import get_settings  # noqa: E402

API_ROOT = "https://generativelanguage.googleapis.com/v1beta"


def list_models(api_key: str) -> list[dict]:
    response = requests.get(
        f"{API_ROOT}/models",
        params={"key": api_key, "pageSize": 200},
        timeout=60,
    )
    response.raise_for_status()
    return response.json().get("models", [])


def main() -> int:
    parser = argparse.ArgumentParser(description="Список доступных моделей Gemini")
    parser.add_argument("--chat", help="Тестовый запрос к супервизор-модели")
    parser.add_argument(
        "--decision",
        action="store_true",
        help="Проверить Decision API (gemini-decision-1) на одном фрагменте",
    )
    args = parser.parse_args()

    settings = get_settings()
    if not settings.gemini_api_key:
        print("GEMINI_API_KEY / GOOGLE_API_KEY не задан в .env")
        return 1

    try:
        models = list_models(settings.gemini_api_key)
    except Exception as exc:  # noqa: BLE001 - сеть/403/ключ
        print(f"Не удалось получить список моделей: {exc}")
        print(
            "Проверьте ключ, доступ к generativelanguage.googleapis.com и VPN/прокси. "
            "403 с HTML-страницей Google — это блок доступа, а не имя модели."
        )
        return 1
    chat_models = [
        m["name"].split("/")[-1]
        for m in models
        if "generateContent" in m.get("supportedGenerationMethods", [])
    ]
    embed_models = [
        m["name"].split("/")[-1]
        for m in models
        if "embedContent" in m.get("supportedGenerationMethods", [])
    ]

    print("Модели с generateContent:")
    for name in sorted(chat_models):
        print(f"  - {name}")
    print("\nМодели с embedContent:")
    for name in sorted(embed_models):
        print(f"  - {name}")

    print("\nТекущая конфигурация:")
    print(f"  GEMINI_SUPERVISOR_MODEL = {settings.supervisor_model}")
    print(f"  GEMINI_SUBAGENT_MODEL   = {settings.subagent_model}")
    print(f"  GEMINI_EMBEDDING_MODEL  = {settings.embedding_model}")
    print(f"  RERANK_MODEL            = {settings.rerank_model} (Decision API, v1beta)")
    print(
        f"  Embedding limits        = {settings.embedding_rpm} RPM / "
        f"{settings.embedding_tpm} TPM / {settings.embedding_rpd} RPD"
    )
    print(
        f"  Decision limits         = {settings.rerank_rpm} RPM / "
        f"{settings.rerank_tpm} TPM / {settings.rerank_rpd} RPD"
    )
    print(f"  LLM_RATE_LIMIT_PER_MINUTE = {settings.llm_rate_limit_per_minute}")

    for label, model in (
        ("supervisor", settings.supervisor_model),
        ("subagent", settings.subagent_model),
    ):
        print(f"  [{label}] {'OK' if model in chat_models else 'НЕ НАЙДЕНА'} ({model})")
    print(
        f"  [embedding] "
        f"{'OK' if settings.embedding_model in embed_models else 'НЕ НАЙДЕНА'} "
        f"({settings.embedding_model})"
    )

    if args.chat:
        from langchain_google_genai import ChatGoogleGenerativeAI

        llm = ChatGoogleGenerativeAI(
            model=settings.supervisor_model,
            google_api_key=settings.gemini_api_key,
            temperature=0,
        )
        print("\nОтвет модели:", llm.invoke(args.chat).content)

    if args.decision:
        from app.rag import _decision_probs

        print("\nПроверка Decision 1 (ожидаем оценку 0..1):")
        result = _decision_probs(
            "Сколько стоит парковка за сутки?",
            [
                {
                    "text": "Подземная парковка стоит 500 ₽ за сутки, высота въезда 2 метра.",
                    "source": "test",
                    "section": "Парковка",
                }
            ],
        )
        print("  ", result if result is not None else "недоступен (см. лог)")
        if result is None:
            return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
