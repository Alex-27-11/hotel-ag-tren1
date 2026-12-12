"""RAG-слой: чанкинг текстов отеля, эмбеддинги Gemini, Qdrant и реранк Decision 1.

Поиск состоит из трёх ступеней:

* **dense** — косинусный поиск по эмбеддингам Gemini в Qdrant;
* **hybrid** — dense + BM25 по тем же чанкам, слияние через Reciprocal Rank Fusion;
* **hybrid_rerank** — топ гибридного пула оценивает Gemini Decision 1
  (`gemini-decision-1`) одним запросом с N вопросами-рубриками.

Реранк нужен, потому что dense-поиск путает близкие темы: два бассейна,
три ресторана, разные типы парковок. Decision оценивает фрагменты по рубрике 0–4
и возвращает нормированную оценку, которая используется и для сортировки,
и для отсечки «в базе нет ответа».
"""

from __future__ import annotations

import hashlib
import logging
import math
import re
import threading
import time
import uuid
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Any

from langchain_google_genai import GoogleGenerativeAIEmbeddings
from pydantic import SecretStr
from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels

from app.config import get_settings
from app.rate_limit import (
    RateLimitExceeded,
    estimate_tokens,
    get_embedding_rate_limiter,
    get_rerank_rate_limiter,
)

logger = logging.getLogger(__name__)

# Стабильный namespace, чтобы id точек были одинаковыми при повторной индексации.
POINT_NAMESPACE = uuid.UUID("6f9619ff-8b86-d011-b42d-00c04fc964ff")
EMBED_BATCH_SIZE = 16
EMBED_MAX_RETRIES = 5
EMBED_BATCH_PAUSE = 1.0

RRF_K = 60
BM25_K1 = 1.5
BM25_B = 0.75
DECISION_MAX_RETRIES = 2

# Рубрика Decision: 0 — не относится, 4 — прямо и полно отвечает.
# Ожидаемый score нормируется в 0..1 и сравнивается с RERANK_MIN_PROB.
RERANK_LEVELS = (
    "Фрагмент не относится к вопросу.",
    "Фрагмент лишь упоминает тему.",
    "Фрагмент содержит общее описание или частичный факт; для точного ответа его недостаточно.",
    "Фрагмент содержит конкретный факт, который прямо отвечает на вопрос.",
    "Фрагмент содержит полный конкретный ответ: число, время, правило или название.",
)

# Частые слова запросов и служебная лексика: в BM25 они только добавляют шум.
STOPWORDS = frozenset(  # noqa: SIM905 - многострочный список читается лучше литерала
    """
    а без бы был была были было быть в вам вас весь во вот все всего всех вы где да
    даже для до его ее если есть еще же за здесь и из или им их к как какая какие
    каком какой когда кто ли либо мне можно мы на над надо нам нас не него нее нет
    ни но ну о об однако он она они оно от очень по под при про с сам свою себе
    себя так также такой там те тем то того тоже той только том ты у уже хотя чего
    чей чем через что чтобы чье чья эта эти это этого этой этом этот я
    """.split()  # noqa: SIM905
)

# Мягкая нормализация русских окончаний. Полноценный стеммер здесь не нужен:
# BM25 ищет лексические совпадения, а не разбирает морфологию.
_SUFFIXES = tuple(
    sorted(
        {
            "иями",
            "ями",
            "ами",
            "ого",
            "ему",
            "ому",
            "ыми",
            "ими",
            "ей",
            "ой",
            "ий",
            "ый",
            "ая",
            "ое",
            "ые",
            "ую",
            "юю",
            "ия",
            "ии",
            "ов",
            "ев",
            "ам",
            "ям",
            "ах",
            "ях",
            "ом",
            "ем",
            "а",
            "я",
            "ы",
            "и",
            "у",
            "ю",
            "е",
            "о",
            "ь",
        },
        key=len,
        reverse=True,
    )
)

_WORD_RE = re.compile(r"[а-яёa-z0-9]+")
_BM25_LOCK = threading.Lock()
_BM25_CACHE: dict[str, _BM25Index] = {}


class RagNotReady(RuntimeError):
    """Векторная база недоступна или коллекция ещё не создана."""


# ---------------------------------------------------------------------------
# Клиенты
# ---------------------------------------------------------------------------
@lru_cache
def get_client() -> QdrantClient:
    settings = get_settings()
    settings.validate_qdrant()
    return QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key, timeout=60)


@lru_cache
def get_decision_client():
    """Клиент Gemini Decision 1.

    Decision API живёт на ``v1beta``, тогда как обычный ``genai.Client``
    по умолчанию использует ``v1``. Поэтому создаём отдельный клиент
    с явной версией API, но тем же самым ключом, что и остальные модели.
    """
    from google import genai
    from google.genai import types

    settings = get_settings()
    settings.validate_llm()
    return genai.Client(
        api_key=settings.gemini_api_key,
        http_options=types.HttpOptions(api_version="v1beta"),
    )


def _is_retryable(exc: Exception) -> bool:
    """403/400/404 повторять бессмысленно: это ключ, модель или доступ."""
    text = str(exc).lower()
    retryable = (
        "429",
        "503",
        "500",
        "timeout",
        "timed out",
        "connection",
        "10060",
        "unavailable",
        "resource_exhausted",
    )
    return any(token in text for token in retryable)


def _embed(texts: list[str], task_type: str = "retrieval_document") -> list[list[float]]:
    """Эмбеддинги с ретраями: у бесплатного тарифа Gemini бывают 429/503."""
    settings = get_settings()
    # В langchain-google-genai поле называется google_api_key, но объявлено
    # с alias="api_key" и типом SecretStr; Pylance видит только alias.
    embeddings = GoogleGenerativeAIEmbeddings(
        model=f"models/{settings.embedding_model}",
        api_key=SecretStr(settings.gemini_api_key),
        task_type=task_type,
    )
    vectors: list[list[float]] = []
    limiter = get_embedding_rate_limiter()
    batches = list(range(0, len(texts), EMBED_BATCH_SIZE))
    for batch_number, start in enumerate(batches):
        batch = texts[start : start + EMBED_BATCH_SIZE]
        try:
            limiter.acquire(sum(estimate_tokens(text) for text in batch))
        except RateLimitExceeded as exc:
            raise RuntimeError(f"Квота Gemini Embedding исчерпана: {exc}") from exc
        for attempt in range(1, EMBED_MAX_RETRIES + 1):
            try:
                vectors.extend(embeddings.embed_documents(batch))
                break
            except Exception as exc:  # noqa: BLE001 - внешний сервис
                if attempt == EMBED_MAX_RETRIES or not _is_retryable(exc):
                    raise
                # Free Tier Gemini отвечает RetryInfo «повторить через 18 с»,
                # поэтому короткие паузы 2/4/8 секунд не помогают.
                delay = min(60, 5 * 2 ** (attempt - 1))
                logger.warning(
                    "Gemini embeddings ошибка (%s), повтор через %s с (попытка %s/%s)",
                    exc,
                    delay,
                    attempt,
                    EMBED_MAX_RETRIES,
                )
                time.sleep(delay)
        if batch_number + 1 < len(batches):
            time.sleep(EMBED_BATCH_PAUSE)
    return [normalize(vector) for vector in vectors]


def normalize(vector: list[float]) -> list[float]:
    """Приводит вектор к единичной длине (Gemini нормализует только размерность 3072)."""
    norm = math.sqrt(sum(value * value for value in vector))
    if not norm:
        return vector
    return [value / norm for value in vector]


@lru_cache(maxsize=128)
def _embed_query(text: str) -> list[float]:
    """Кэш эмбеддинга запроса: ablation-прогон делает 3 поиска по одному вопросу."""
    return _embed([text], task_type="retrieval_query")[0]


# ---------------------------------------------------------------------------
# Чанкинг
# ---------------------------------------------------------------------------
def _hard_split(text: str, size: int, overlap: int) -> list[str]:
    pieces: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            cut = text.rfind(" ", start + size // 2, end)
            if cut != -1:
                end = cut
        piece = text[start:end].strip()
        if piece:
            pieces.append(piece)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return pieces


def split_text(text: str, size: int, overlap: int) -> list[str]:
    """Режет текст по абзацам, не разрывая их без необходимости."""
    paragraphs = [block.strip() for block in re.split(r"\n\s*\n", text) if block.strip()]
    chunks: list[str] = []
    current = ""
    tail = ""

    for paragraph in paragraphs:
        if len(paragraph) > size:
            if current:
                chunks.append(current)
                tail = current[-overlap:] if overlap else ""
                current = ""
            chunks.extend(_hard_split(paragraph, size, overlap))
            tail = chunks[-1][-overlap:] if overlap and chunks else ""
            continue

        candidate = f"{current}\n\n{paragraph}" if current else paragraph
        if len(candidate) <= size:
            current = candidate
            continue

        if current:
            chunks.append(current)
            tail = current[-overlap:] if overlap else ""
        current = f"{tail}\n\n{paragraph}" if tail else paragraph
        if len(current) > size:
            current = paragraph

    if current:
        chunks.append(current)
    return chunks


def _parse_sections(text: str) -> list[tuple[str, str]]:
    """Возвращает список (заголовок секции, текст секции).

    Поддерживает три уровня: ``#`` — название документа, ``##`` — секция,
    ``###`` — подраздел. Подраздел получает составной заголовок
    «Секция — Подраздел», чтобы факт не терял контекст при нарезке.
    """
    title = ""
    section = ""
    subsection = ""
    body: list[str] = []
    sections: list[tuple[str, str]] = []

    def flush() -> None:
        content = "\n".join(body).strip()
        if content:
            if subsection:
                label = f"{section} — {subsection}" if section else subsection
            else:
                label = section or title or "Общая информация"
            sections.append((label, content))
        body.clear()

    for line in text.splitlines():
        if line.startswith("### "):
            flush()
            subsection = line[4:].strip()
        elif line.startswith("## "):
            flush()
            section = line[3:].strip()
            subsection = ""
        elif line.startswith("# "):
            flush()
            title = line[2:].strip()
            section = ""
            subsection = ""
        else:
            body.append(line)
    flush()
    return sections


def load_chunks() -> list[dict[str, Any]]:
    """Читает markdown-файлы отеля и превращает их в чанки с метаданными."""
    settings = get_settings()
    source_dir = Path(settings.hotel_info_dir)
    if not source_dir.exists():
        raise FileNotFoundError(f"Не найдена папка с текстами отеля: {source_dir}")

    chunks: list[dict[str, Any]] = []
    for path in sorted(source_dir.glob("*.md")):
        raw = path.read_text(encoding="utf-8")
        for section, body in _parse_sections(raw):
            for piece in split_text(body, settings.rag_chunk_size, settings.rag_chunk_overlap):
                # В эмбеддинг уходит заголовок: иначе ответ без вопроса («пароль
                # указан на карточке») теряет контекст и плохо находится по запросу.
                chunks.append(
                    {
                        "text": piece,
                        "embed_text": f"{section}\n\n{piece}",
                        "source": path.name,
                        "section": section,
                        "chunk_index": len(chunks),
                    }
                )
    if not chunks:
        raise RuntimeError(f"В {source_dir} не найдено ни одного текстового чанка.")
    return chunks


def chunks_fingerprint(chunks: list[dict[str, Any]] | None = None) -> str:
    """Отпечаток содержимого базы знаний.

    Меняется при любой правке текстов, поэтому по нему можно отличить
    «индекс актуален» от «документы изменились, нужна переиндексация».
    """
    items = chunks if chunks is not None else load_chunks()
    digest = hashlib.sha256()
    for chunk in items:
        # Хэшируем и текст, который реально уходит в эмбеддинг: смена заголовка
        # или префикса должна приводить к переиндексации.
        embedded = chunk.get("embed_text") or chunk["text"]
        digest.update(f"{chunk['source']}\x1f{chunk['section']}\x1f{embedded}\n\x1e".encode())
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# BM25
# ---------------------------------------------------------------------------
def _stem(token: str) -> str:
    for suffix in _SUFFIXES:
        if token.endswith(suffix) and len(token) - len(suffix) >= 4:
            return token[: -len(suffix)]
    return token


def _tokenize(text: str) -> list[str]:
    text = text.lower().replace("ё", "е")
    return [
        _stem(token)
        for token in _WORD_RE.findall(text)
        if len(token) > 2 and token not in STOPWORDS
    ]


class _BM25Index:
    """Разреженный индекс по тем же чанкам, что лежат в Qdrant."""

    def __init__(self, chunks: list[dict[str, Any]]) -> None:
        self.chunks = chunks
        self.docs = [_tokenize(chunk.get("embed_text") or chunk["text"]) for chunk in chunks]
        self.doc_len = [len(doc) for doc in self.docs]
        self.avgdl = sum(self.doc_len) / len(self.doc_len) if self.doc_len else 0.0
        self.term_freq = [Counter(doc) for doc in self.docs]
        document_freq: Counter[str] = Counter()
        for doc in self.docs:
            document_freq.update(set(doc))
        total = len(self.docs)
        self.idf = {
            term: math.log(1 + (total - freq + 0.5) / (freq + 0.5))
            for term, freq in document_freq.items()
        }

    def search(self, query: str, limit: int) -> list[tuple[float, int]]:
        terms = _tokenize(query)
        if not terms or not self.docs:
            return []
        scores: list[tuple[float, int]] = []
        for index, frequencies in enumerate(self.term_freq):
            length_norm = 1 - BM25_B + BM25_B * self.doc_len[index] / (self.avgdl or 1)
            score = 0.0
            for term in terms:
                frequency = frequencies.get(term)
                if not frequency:
                    continue
                denominator = frequency + BM25_K1 * length_norm
                score += self.idf.get(term, 0.0) * frequency * (BM25_K1 + 1) / denominator
            if score > 0:
                scores.append((score, index))
        scores.sort(key=lambda item: item[0], reverse=True)
        return scores[:limit]


def _bm25_index() -> _BM25Index:
    chunks = load_chunks()
    fingerprint = chunks_fingerprint(chunks)
    with _BM25_LOCK:
        index = _BM25_CACHE.get(fingerprint)
        if index is None:
            index = _BM25Index(chunks)
            _BM25_CACHE.clear()
            _BM25_CACHE[fingerprint] = index
        return index


# ---------------------------------------------------------------------------
# Qdrant
# ---------------------------------------------------------------------------
def collection_exists(client: QdrantClient | None = None) -> bool:
    client = client or get_client()
    return bool(client.collection_exists(get_settings().qdrant_collection))


def _collection_dimension(client: QdrantClient) -> int | None:
    info = client.get_collection(get_settings().qdrant_collection)
    vectors = info.config.params.vectors
    if isinstance(vectors, dict):
        first = next(iter(vectors.values()), None)
        return getattr(first, "size", None)
    return getattr(vectors, "size", None)


def _collection_metadata(client: QdrantClient) -> dict[str, Any]:
    """Метаданные коллекции: отпечаток текстов и модель эмбеддингов."""
    try:
        info = client.get_collection(get_settings().qdrant_collection)
        return dict(info.config.metadata or {})
    except Exception:  # noqa: BLE001 - метаданные не критичны для работы
        logger.warning("Не удалось прочитать метаданные коллекции", exc_info=True)
        return {}


def recreate_collection(
    client: QdrantClient | None = None, metadata: dict[str, Any] | None = None
) -> None:
    settings = get_settings()
    client = client or get_client()
    if client.collection_exists(settings.qdrant_collection):
        client.delete_collection(settings.qdrant_collection)
    client.create_collection(
        collection_name=settings.qdrant_collection,
        vectors_config=qmodels.VectorParams(
            size=settings.embedding_dim,
            distance=qmodels.Distance.COSINE,
        ),
        metadata=metadata,
    )
    logger.info("Создана коллекция %s (dim=%s)", settings.qdrant_collection, settings.embedding_dim)


def _skip_reason(
    count: int,
    dimension: int | None,
    stored: dict[str, Any],
    fingerprint: str,
) -> str | None:
    """Возвращает причину переиндексации или None, если индекс актуален."""
    settings = get_settings()
    if count == 0:
        return "коллекция пуста"
    if dimension != settings.embedding_dim:
        return f"размерность коллекции {dimension} != EMBEDDING_DIM={settings.embedding_dim}"
    stored_model = stored.get("embedding_model")
    if stored_model and stored_model != settings.embedding_model:
        return f"модель эмбеддингов {stored_model} != {settings.embedding_model}"
    stored_fingerprint = stored.get("fingerprint")
    if not stored_fingerprint:
        return "нет отпечатка индекса (коллекция создана старой версией)"
    if stored_fingerprint != fingerprint:
        return "тексты базы знаний изменились"
    return None


def ingest(force: bool = False) -> dict[str, Any]:
    """Создаёт коллекцию (если нужно) и загружает чанки с эмбеддингами Gemini."""
    settings = get_settings()
    settings.validate_qdrant()
    settings.validate_llm()
    client = get_client()

    chunks = load_chunks()
    fingerprint = chunks_fingerprint(chunks)
    metadata = {
        "fingerprint": fingerprint,
        "embedding_model": settings.embedding_model,
        "embedding_dim": settings.embedding_dim,
    }

    exists = client.collection_exists(settings.qdrant_collection)
    if exists and not force:
        count = client.count(settings.qdrant_collection, exact=True).count
        dimension = _collection_dimension(client)
        reason = _skip_reason(count, dimension, _collection_metadata(client), fingerprint)
        if reason is None:
            logger.info(
                "Коллекция %s актуальна (%s точек), индексация не нужна.",
                settings.qdrant_collection,
                count,
            )
            return {
                "status": "skipped",
                "collection": settings.qdrant_collection,
                "points": count,
                "reason": "тексты не изменились",
            }
        logger.info("Переиндексация %s: %s", settings.qdrant_collection, reason)
    elif force:
        logger.info("Переиндексация %s: force=True", settings.qdrant_collection)

    recreate_collection(client, metadata=metadata)
    texts = [chunk.get("embed_text") or chunk["text"] for chunk in chunks]
    vectors = _embed(texts, task_type="retrieval_document")

    points = [
        qmodels.PointStruct(
            id=str(uuid.uuid5(POINT_NAMESPACE, f"{chunk['source']}:{chunk['chunk_index']}")),
            vector=vector,
            payload=chunk,
        )
        for chunk, vector in zip(chunks, vectors, strict=True)
    ]
    for start in range(0, len(points), 64):
        client.upsert(
            collection_name=settings.qdrant_collection,
            points=points[start : start + 64],
            wait=True,
        )

    count = client.count(settings.qdrant_collection, exact=True).count
    logger.info("Загружено %s чанков в Qdrant (%s точек).", len(chunks), count)
    return {
        "status": "indexed",
        "collection": settings.qdrant_collection,
        "points": count,
        "chunks": len(chunks),
        "sources": sorted({chunk["source"] for chunk in chunks}),
    }


def _dense_search(query: str, limit: int) -> list[dict[str, Any]]:
    """Косинусный поиск без порога: нужен как первый этап гибрида."""
    settings = get_settings()
    client = get_client()
    if not client.collection_exists(settings.qdrant_collection):
        raise RagNotReady(
            "Коллекция Qdrant ещё не создана. Выполните: python -m scripts.ingest_rag"
        )

    vector = _embed_query(query)
    result = client.query_points(
        collection_name=settings.qdrant_collection,
        query=vector,
        limit=limit,
        with_payload=True,
    )
    hits: list[dict[str, Any]] = []
    for point in result.points:
        payload = point.payload or {}
        score = round(float(point.score), 4)
        hits.append(
            {
                "text": payload.get("text", ""),
                "source": payload.get("source", ""),
                "section": payload.get("section", ""),
                "chunk_index": payload.get("chunk_index"),
                "score": score,
                "dense_score": score,
                "score_kind": "cosine",
            }
        )
    return hits


def _hit_key(hit: dict[str, Any]) -> str:
    if hit.get("chunk_index") is not None:
        return f"{hit.get('source', '')}:{hit['chunk_index']}"
    return f"{hit.get('source', '')}:{hit.get('section', '')}:{hit.get('text', '')[:80]}"


def _chunk_hit(chunk: dict[str, Any]) -> dict[str, Any]:
    return {
        "text": chunk.get("text", ""),
        "source": chunk.get("source", ""),
        "section": chunk.get("section", ""),
        "chunk_index": chunk.get("chunk_index"),
        "score": 0.0,
        "dense_score": None,
        "score_kind": "rrf",
    }


def _hybrid_candidates(query: str) -> list[dict[str, Any]]:
    """Dense + BM25, слияние через Reciprocal Rank Fusion."""
    settings = get_settings()
    index = _bm25_index()
    dense = _dense_search(query, settings.rag_candidates)
    sparse = index.search(query, settings.rag_candidates)

    fused: dict[str, dict[str, Any]] = {}
    for rank, hit in enumerate(dense, start=1):
        entry = dict(hit)
        entry["dense_rank"] = rank
        entry["bm25_score"] = None
        entry["bm25_rank"] = None
        entry["rrf_score"] = 1 / (RRF_K + rank)
        fused[_hit_key(entry)] = entry

    for rank, (score, chunk_index) in enumerate(sparse, start=1):
        chunk = index.chunks[chunk_index]
        key = _hit_key(_chunk_hit(chunk))
        entry = fused.get(key)
        if entry is None:
            entry = _chunk_hit(chunk)
            entry["dense_rank"] = None
            fused[key] = entry
        entry["bm25_score"] = round(score, 4)
        entry["bm25_rank"] = rank
        entry["rrf_score"] = entry.get("rrf_score", 0.0) + 1 / (RRF_K + rank)

    if not fused:
        return []

    max_rrf = max(entry["rrf_score"] for entry in fused.values()) or 1.0
    for entry in fused.values():
        entry["score"] = round(entry["rrf_score"] / max_rrf, 4)
        entry["score_kind"] = "rrf"

    return sorted(
        fused.values(),
        key=lambda entry: (
            -entry["rrf_score"],
            entry.get("dense_rank") or 10**6,
        ),
    )


# ---------------------------------------------------------------------------
# Gemini Decision 1: реранк
# ---------------------------------------------------------------------------
def _decision_probs(query: str, batch: list[dict[str, Any]]) -> dict[int, float] | None:
    """Один запрос Decision на пачку фрагментов.

    Вопросы — рубрики ``score`` с уровнями 0–4: модель возвращает не бинарное
    «да/нет» (оно насыщается на 0.95 у любой близкой темы), а ожидаемый уровень
    релевантности. Делим его на 4 и получаем шкалу 0..1 для ``RERANK_MIN_PROB``.
    Возвращает None, если сервис недоступен — тогда вызывающий код откатывается
    на гибридный поиск.
    """
    settings = get_settings()
    fragments: list[str] = []
    questions: dict[str, dict[str, Any]] = {}
    max_level = max(1, len(RERANK_LEVELS) - 1)
    for number, hit in enumerate(batch, start=1):
        snippet = " ".join(str(hit.get("text", "")).split())[: settings.rerank_snippet_chars]
        fragments.append(
            f"ФРАГМЕНТ {number} — {hit.get('source', '')} / {hit.get('section', '')}\n{snippet}"
        )
        questions[f"f{number}"] = {
            "type": "score",
            "instructions": (
                f"Оцени фрагмент {number}. Ставь 3–4 только если в нём есть конкретный факт "
                "(число, время, правило, название), который прямо отвечает на вопрос. "
                "Общие обзоры, справочники отеля и вскользь упомянутые факты — не выше 2. "
                "Учитывай только этот фрагмент."
            ),
            "criteria": list(RERANK_LEVELS),
        }

    payload = f"Вопрос гостя: {query}\n\n" + "\n\n".join(fragments)
    try:
        get_rerank_rate_limiter().acquire(estimate_tokens(payload) + 120 * len(batch))
    except RateLimitExceeded as exc:
        logger.warning("Gemini Decision: квота исчерпана (%s) — откат на гибрид", exc)
        return None
    for attempt in range(1, DECISION_MAX_RETRIES + 1):
        try:
            response = get_decision_client().decisions.create(
                model=settings.rerank_model,
                input=payload,
                questions=questions,
            )
            answers = response.answers or {}
            probabilities: dict[int, float] = {}
            for number in range(1, len(batch) + 1):
                answer = answers.get(f"f{number}")
                raw_score = getattr(answer, "score", None) if answer is not None else None
                if raw_score is None:
                    probabilities[number] = 0.0
                    continue
                probabilities[number] = max(0.0, min(1.0, float(raw_score) / max_level))
            return probabilities
        except Exception as exc:  # noqa: BLE001 - внешний сервис
            if attempt == DECISION_MAX_RETRIES or not _is_retryable(exc):
                logger.warning("Gemini Decision недоступен (%s) — откат на гибридный поиск", exc)
                return None
            time.sleep(2**attempt)
    return None


def _rerank_hits(query: str, hits: list[dict[str, Any]]) -> list[dict[str, Any]] | None:
    """Оценивает фрагменты через Decision и возвращает их с оценкой 0..1."""
    settings = get_settings()
    if not hits:
        return []
    batch_size = max(1, settings.rerank_batch_size)
    ranked: list[dict[str, Any]] = []
    for start in range(0, len(hits), batch_size):
        batch = hits[start : start + batch_size]
        probabilities = _decision_probs(query, batch)
        if probabilities is None:
            return None
        for offset, hit in enumerate(batch, start=1):
            probability = round(probabilities.get(offset, 0.0), 4)
            # RRF-приор сохраняет порядок dense/BM25; Decision его корректирует.
            prior = float(hit.get("score", 0.0) or 0.0)
            blend = settings.rerank_blend * probability + (1 - settings.rerank_blend) * prior
            ranked.append(
                {
                    **hit,
                    "rerank_prob": probability,
                    "score": round(blend, 4),
                    "score_kind": "decision",
                }
            )
    ranked.sort(
        key=lambda hit: (
            -hit.get("score", 0.0),
            -hit.get("rerank_prob", 0.0),
            -hit.get("rrf_score", 0.0),
        )
    )
    return ranked


def _normalize_mode(mode: str | None) -> str:
    settings = get_settings()
    value = (mode or settings.rag_mode or "hybrid_rerank").strip().lower().replace("-", "_")
    aliases = {
        "dense": "dense",
        "cosine": "dense",
        "bm25": "bm25",
        "sparse": "bm25",
        "hybrid": "hybrid",
        "rerank": "hybrid_rerank",
        "decision": "hybrid_rerank",
        "hybrid_rerank": "hybrid_rerank",
    }
    normalized = aliases.get(value)
    if normalized is None:
        logger.warning("Неизвестный RAG_MODE=%r, использую hybrid_rerank", value)
        return "hybrid_rerank"
    return normalized


def _passes_threshold(hit: dict[str, Any], threshold: float, bm25_threshold: float) -> bool:
    if threshold <= 0:
        return True
    dense_ok = hit.get("dense_score") is not None and hit["dense_score"] >= threshold
    sparse_ok = (hit.get("bm25_score") or 0) >= bm25_threshold
    return dense_ok or sparse_ok


def retrieve(
    query: str,
    top_k: int | None = None,
    min_score: float | None = None,
    min_prob: float | None = None,
    mode: str | None = None,
) -> list[dict[str, Any]]:
    """Поиск по базе знаний отеля.

    ``mode``: ``dense``, ``hybrid`` или ``hybrid_rerank`` (по умолчанию из настроек).
    ``min_score`` — порог косинуса/BM25 для dense и hybrid; ``min_prob`` — порог
    вероятности Decision для режима с реранком. Для eval оба можно выставить в 0,
    чтобы измерять ранжирование без отсечки.
    """
    settings = get_settings()
    resolved_mode = _normalize_mode(mode)
    limit = top_k or settings.rag_top_k
    threshold = settings.rag_min_score if min_score is None else min_score
    probability_threshold = settings.rerank_min_prob if min_prob is None else min_prob

    if resolved_mode == "dense":
        hits = _dense_search(query, max(settings.rag_candidates, limit))
        return [hit for hit in hits if threshold <= 0 or hit["score"] >= threshold][:limit]

    if resolved_mode == "bm25":
        sparse_threshold = settings.rag_bm25_min_score if min_score is None else min_score
        index = _bm25_index()
        hits: list[dict[str, Any]] = []
        for score, chunk_index in index.search(query, max(settings.rag_candidates, limit)):
            chunk = index.chunks[chunk_index]
            hit = _chunk_hit(chunk)
            hit["score"] = round(score, 4)
            hit["bm25_score"] = round(score, 4)
            hit["score_kind"] = "bm25"
            if sparse_threshold <= 0 or score >= sparse_threshold:
                hits.append(hit)
        return hits[:limit]

    fused = _hybrid_candidates(query)
    if resolved_mode == "hybrid":
        filtered = [
            hit for hit in fused if _passes_threshold(hit, threshold, settings.rag_bm25_min_score)
        ]
        return filtered[:limit]

    pooled = fused[: max(1, settings.rerank_candidates)]
    ranked = _rerank_hits(query, pooled)
    if ranked is None:
        # Decision недоступен: честно отдаём гибрид, чтобы агент не остался без ответа.
        filtered = [
            hit for hit in fused if _passes_threshold(hit, threshold, settings.rag_bm25_min_score)
        ]
        return filtered[:limit]

    return [
        hit
        for hit in ranked
        if probability_threshold <= 0 or hit["rerank_prob"] >= probability_threshold
    ][:limit]


def format_hits(hits: list[dict[str, Any]]) -> str:
    if not hits:
        return "В базе знаний отеля ничего не найдено по этому запросу."
    labels = {"decision": "оценка", "cosine": "косинус", "rrf": "RRF", "bm25": "BM25"}
    blocks = []
    for index, hit in enumerate(hits, start=1):
        label = labels.get(str(hit.get("score_kind")), "оценка")
        blocks.append(
            f"[{index}] {hit['source']} → {hit['section']} ({label} {hit['score']})\n{hit['text']}"
        )
    return "\n\n".join(blocks)


def rag_status() -> dict[str, Any]:
    settings = get_settings()
    if not settings.qdrant_url or not settings.qdrant_api_key:
        return {"ready": False, "error": "QDRANT_URL / QDRANT_API_KEY не заданы"}
    try:
        client = get_client()
        exists = client.collection_exists(settings.qdrant_collection)
        count = client.count(settings.qdrant_collection, exact=True).count if exists else 0
        return {
            "ready": exists and count > 0,
            "collection": settings.qdrant_collection,
            "points": count,
            "embedding_model": settings.embedding_model,
            "embedding_dim": settings.embedding_dim,
            "mode": _normalize_mode(None),
            "rerank_model": settings.rerank_model,
            "embedding_limits": get_embedding_rate_limiter().status(),
            "rerank_limits": get_rerank_rate_limiter().status(),
        }
    except Exception as exc:  # noqa: BLE001 - health-check не должен падать
        return {"ready": False, "collection": settings.qdrant_collection, "error": str(exc)}


def ensure_rag_ready() -> dict[str, Any]:
    """Вызывается на старте приложения: при необходимости индексирует тексты.

    Возвращает единый статус (``ready``, ``points``, ...) с полем ``ingest`` —
    результатом последней индексации.
    """
    settings = get_settings()
    ingest_result: dict[str, Any]
    try:
        if settings.auto_ingest:
            ingest_result = ingest(force=False)
        else:
            ingest_result = {"status": "disabled", "reason": "AUTO_INGEST=false"}
    except Exception as exc:  # noqa: BLE001 - приложение должно подняться даже без RAG
        logger.warning("RAG не готов: %s", exc)
        ingest_result = {"status": "error", "error": str(exc)}

    status = rag_status()
    status["ingest"] = ingest_result
    return status
