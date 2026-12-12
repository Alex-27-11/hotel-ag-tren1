"""Конфигурация приложения.

Все значения читаются из переменных окружения / файла .env.
Порядок поиска для ключа Gemini: GEMINI_API_KEY -> GOOGLE_API_KEY.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import AliasChoices, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # --- LLM ---
    gemini_api_key: str = Field(
        default="",
        validation_alias=AliasChoices("GEMINI_API_KEY", "GOOGLE_API_KEY"),
    )
    supervisor_model: str = Field(
        default="gemini-3.5-flash-lite",
        validation_alias=AliasChoices("GEMINI_SUPERVISOR_MODEL", "SUPERVISOR_MODEL"),
    )
    subagent_model: str = Field(
        default="gemini-3.1-flash-lite",
        validation_alias=AliasChoices("GEMINI_SUBAGENT_MODEL", "SUBAGENT_MODEL"),
    )
    embedding_model: str = Field(
        default="gemini-embedding-001",
        validation_alias=AliasChoices("GEMINI_EMBEDDING_MODEL", "EMBEDDING_MODEL"),
    )
    embedding_dim: int = Field(default=3072, validation_alias=AliasChoices("EMBEDDING_DIM"))
    # Free Tier Gemini Embedding 1: 100 запросов/мин, 30k токенов/мин, 1k/сутки.
    embedding_rpm: int = Field(default=100, validation_alias=AliasChoices("EMBEDDING_RPM"))
    embedding_tpm: int = Field(default=30000, validation_alias=AliasChoices("EMBEDDING_TPM"))
    embedding_rpd: int = Field(default=1000, validation_alias=AliasChoices("EMBEDDING_RPD"))
    # Общий лимит вызовов LLM (супервизор + подагенты) за скользящую минуту.
    # 0 — выключить. По умолчанию 14, чтобы гарантированно не превышать 15 RPM.
    llm_rate_limit_per_minute: int = Field(
        default=14, validation_alias=AliasChoices("LLM_RATE_LIMIT_PER_MINUTE")
    )

    # --- Qdrant ---
    qdrant_url: str = Field(default="", validation_alias=AliasChoices("QDRANT_URL"))
    qdrant_api_key: str = Field(default="", validation_alias=AliasChoices("QDRANT_API_KEY"))
    qdrant_collection: str = Field(
        default="hotel_info", validation_alias=AliasChoices("QDRANT_COLLECTION")
    )
    rag_top_k: int = Field(default=4, validation_alias=AliasChoices("RAG_TOP_K"))
    rag_chunk_size: int = Field(default=800, validation_alias=AliasChoices("RAG_CHUNK_SIZE"))
    rag_chunk_overlap: int = Field(default=100, validation_alias=AliasChoices("RAG_CHUNK_OVERLAP"))
    # Режим поиска: dense — только косинус, hybrid — BM25 + RRF,
    # hybrid_rerank — гибрид и реранк Gemini Decision 1.
    rag_mode: str = Field(default="hybrid_rerank", validation_alias=AliasChoices("RAG_MODE"))
    rag_candidates: int = Field(default=30, validation_alias=AliasChoices("RAG_CANDIDATES"))
    rag_min_score: float = Field(default=0.70, validation_alias=AliasChoices("RAG_MIN_SCORE"))
    # Порог BM25 для гибридного режима: отсекает случайные лексические совпадения.
    rag_bm25_min_score: float = Field(
        default=8.0, validation_alias=AliasChoices("RAG_BM25_MIN_SCORE")
    )

    # --- Реранк Gemini Decision 1 ---
    rerank_model: str = Field(
        default="gemini-decision-1", validation_alias=AliasChoices("RERANK_MODEL")
    )
    rerank_candidates: int = Field(default=20, validation_alias=AliasChoices("RERANK_CANDIDATES"))
    rerank_min_prob: float = Field(default=0.50, validation_alias=AliasChoices("RERANK_MIN_PROB"))
    # Сколько символов фрагмента отправлять в decision: для оценки релевантности
    # достаточно начала, а бюджет токенов остаётся предсказуемым.
    rerank_snippet_chars: int = Field(
        default=400, validation_alias=AliasChoices("RERANK_SNIPPET_CHARS")
    )
    rerank_batch_size: int = Field(default=20, validation_alias=AliasChoices("RERANK_BATCH_SIZE"))
    # Итоговая сортировка: 0.8 * оценка Decision + 0.2 * RRF.
    # Чистый Decision иногда ставит общий раздел выше конкретного; RRF-приор
    # сохраняет порядок dense/BM25, но Decision всё ещё может его переставить.
    rerank_blend: float = Field(default=0.8, validation_alias=AliasChoices("RERANK_BLEND"))
    # Free Tier Gemini Decision 1: 200 RPM / 50k TPM / 10k RPD
    # (docs: ai.google.dev/gemini-api/docs/rate-limits, декабрь 2026).
    rerank_rpm: int = Field(default=200, validation_alias=AliasChoices("RERANK_RPM"))
    rerank_tpm: int = Field(default=50000, validation_alias=AliasChoices("RERANK_TPM"))
    rerank_rpd: int = Field(default=10000, validation_alias=AliasChoices("RERANK_RPD"))
    auto_ingest: bool = Field(default=True, validation_alias=AliasChoices("AUTO_INGEST"))

    # --- Наблюдаемость (опционально) ---
    # Трассировка включается, только если заданы оба ключа и установлен пакет
    # `langfuse` (см. README → «Наблюдаемость»). Без пакета приложение работает
    # как обычно: см. app/tracing.py.
    langfuse_public_key: str = Field(
        default="", validation_alias=AliasChoices("LANGFUSE_PUBLIC_KEY")
    )
    langfuse_secret_key: str = Field(
        default="", validation_alias=AliasChoices("LANGFUSE_SECRET_KEY")
    )
    langfuse_base_url: str = Field(default="", validation_alias=AliasChoices("LANGFUSE_BASE_URL"))

    # --- Приложение ---
    orchestrator: str = Field(
        default="supervisor", validation_alias=AliasChoices("AGENT_ORCHESTRATOR")
    )
    sqlite_path: Path = Field(
        default=BASE_DIR / "data" / "hotel.db", validation_alias=AliasChoices("SQLITE_PATH")
    )
    checkpoint_path: Path = Field(
        default=BASE_DIR / "data" / "checkpoints.db",
        validation_alias=AliasChoices("CHECKPOINT_PATH"),
    )
    hotel_info_dir: Path = Field(
        default=BASE_DIR / "data" / "hotel_info", validation_alias=AliasChoices("HOTEL_INFO_DIR")
    )
    recommendations_path: Path = Field(
        default=BASE_DIR / "data" / "concierge" / "recommendations.json",
        validation_alias=AliasChoices("RECOMMENDATIONS_PATH"),
    )
    request_timeout_seconds: float = Field(
        default=180.0, validation_alias=AliasChoices("REQUEST_TIMEOUT_SECONDS")
    )
    chat_rate_limit_per_minute: int = Field(
        default=30, validation_alias=AliasChoices("CHAT_RATE_LIMIT_PER_MINUTE")
    )
    admin_token: str = Field(default="", validation_alias=AliasChoices("ADMIN_TOKEN"))
    cors_origins: str = Field(
        default="http://localhost:5173,http://127.0.0.1:5173,http://localhost:8000,http://127.0.0.1:8000",
        validation_alias=AliasChoices("CORS_ORIGINS"),
    )
    log_level: str = Field(default="INFO", validation_alias=AliasChoices("LOG_LEVEL"))

    @field_validator(
        "sqlite_path", "checkpoint_path", "hotel_info_dir", "recommendations_path", mode="after"
    )
    @classmethod
    def _resolve_relative_paths(cls, value: Path) -> Path:
        """Относительные пути в .env трактуем от корня проекта, а не от CWD."""
        return value if value.is_absolute() else BASE_DIR / value

    # --- Производные значения ---
    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def is_supervisor_mode(self) -> bool:
        return self.orchestrator.strip().lower() != "manual"

    @property
    def tracing_enabled(self) -> bool:
        """Трассировка Langfuse запрошена (ключи заданы)."""
        return bool(self.langfuse_public_key and self.langfuse_secret_key)

    def validate_llm(self) -> None:
        if not self.gemini_api_key:
            raise RuntimeError(
                "Не найден API-ключ Gemini. Добавьте GEMINI_API_KEY (или GOOGLE_API_KEY) в .env"
            )

    def validate_qdrant(self) -> None:
        if not self.qdrant_url or not self.qdrant_api_key:
            raise RuntimeError("Не заданы QDRANT_URL и/или QDRANT_API_KEY в .env")


@lru_cache
def get_settings() -> Settings:
    return Settings()
