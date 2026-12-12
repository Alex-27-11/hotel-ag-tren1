"""FastAPI-приложение: REST API и граф LangGraph для отеля «Морская Гавань»."""

from __future__ import annotations

import asyncio
import logging
import re
import secrets
import time
import uuid
from collections import deque
from contextlib import AsyncExitStack, asynccontextmanager
from datetime import date
from typing import Any

from fastapi import FastAPI, Header, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.errors import GraphRecursionError
from pydantic import BaseModel, Field

from app.config import BASE_DIR, get_settings
from app.db import db_stats, get_booking, init_db, list_bookings, list_rooms
from app.graph import (
    MAX_ITERATIONS,
    build_graph,
    content_to_text,
    extract_agents,
    extract_reply,
    strip_context_prefix,
)
from app.rag import ensure_rag_ready, ingest, rag_status
from app.tracing import tracing_callbacks

logger = logging.getLogger(__name__)
STATIC_DIR = BASE_DIR / "static"

RATE_LIMIT_WINDOW_SECONDS = 60.0
_rate_buckets: dict[str, deque[float]] = {}


def _client_key(request: Request) -> str:
    """IP клиента с учётом X-Forwarded-For (доверять только за своим прокси)."""
    forwarded = request.headers.get("x-forwarded-for", "")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def _enforce_rate_limit(request: Request, limit: int) -> None:
    if limit <= 0:
        return
    now = time.monotonic()
    bucket = _rate_buckets.setdefault(_client_key(request), deque())
    while bucket and now - bucket[0] > RATE_LIMIT_WINDOW_SECONDS:
        bucket.popleft()
    if len(bucket) >= limit:
        raise HTTPException(
            status_code=429,
            detail=(
                f"Слишком много запросов: не более {limit} в минуту. Подождите немного и повторите."
            ),
        )
    bucket.append(now)


# ---------------------------------------------------------------------------
# Схемы API
# ---------------------------------------------------------------------------
class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000, description="Сообщение гостя")
    thread_id: str | None = Field(default=None, description="Id диалога для памяти")
    guest_name: str | None = Field(default=None, description="Имя гостя, если известно")


class ChatResponse(BaseModel):
    reply: str
    thread_id: str
    agents_used: list[str] = []
    elapsed_ms: int


class MessageOut(BaseModel):
    role: str
    name: str | None = None
    content: str


# ---------------------------------------------------------------------------
# Жизненный цикл
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    logging.basicConfig(
        level=getattr(logging, settings.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    # httpx на INFO пишет каждый запрос к Qdrant/Gemini — оставляем WARNING.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpx2").setLevel(logging.WARNING)

    app.state.settings = settings
    app.state.graph = None
    app.state.graph_error = None
    app.state.checkpointer = None
    app.state.rag_status = {"ready": False}

    try:
        app.state.db_stats = await asyncio.to_thread(init_db)
        logger.info("SQLite готов: %s", app.state.db_stats)
    except Exception as exc:  # noqa: BLE001
        logger.exception("Не удалось инициализировать SQLite")
        app.state.db_stats = {"error": str(exc)}

    if settings.auto_ingest:
        app.state.rag_status = await asyncio.to_thread(ensure_rag_ready)
        logger.info("Qdrant: %s", app.state.rag_status)
    else:
        app.state.rag_status = await asyncio.to_thread(rag_status)

    async with AsyncExitStack() as stack:
        # Чекпойнтер в SQLite: история диалогов переживает перезапуск сервера.
        try:
            settings.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            app.state.checkpointer = await stack.enter_async_context(
                AsyncSqliteSaver.from_conn_string(str(settings.checkpoint_path))
            )
            logger.info("Чекпойнтер SQLite: %s", settings.checkpoint_path)
        except Exception:  # noqa: BLE001 - без него граф всё равно поднимется
            logger.exception("Не удалось открыть SQLite-чекпойнтер, использую MemorySaver")

        try:
            app.state.graph = await asyncio.to_thread(build_graph, app.state.checkpointer)
            logger.info("Граф LangGraph собран (%s).", settings.orchestrator)
        except Exception as exc:  # noqa: BLE001 - приложение поднимется, /api/chat вернёт 503
            logger.exception("Не удалось собрать граф")
            app.state.graph_error = str(exc)

        logger.info(
            "Трассировка Langfuse: %s",
            "ключи найдены" if settings.tracing_enabled else "выключена (нет ключей)",
        )

        yield


app = FastAPI(
    title="Hotel Assistant API",
    description="Мультиагентный помощник отеля на LangGraph + Qdrant + Gemini",
    version="1.0.0",
    lifespan=lifespan,
)

settings = get_settings()
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    # Детали исключения остаются в логе, клиенту — только общий текст.
    logger.exception("Необработанная ошибка на %s", request.url.path)
    return JSONResponse(
        status_code=500,
        content={"detail": "Внутренняя ошибка сервера. Попробуйте позже."},
    )


# ---------------------------------------------------------------------------
# Чат
# ---------------------------------------------------------------------------
@app.post("/api/chat", response_model=ChatResponse)
async def chat(payload: ChatRequest, request: Request) -> ChatResponse:
    graph = request.app.state.graph
    if graph is None:
        raise HTTPException(
            status_code=503,
            detail=(
                "LLM-граф не инициализирован. Проверьте GEMINI_API_KEY и QDRANT_* в .env, "
                "затем перезапустите сервер."
            ),
        )

    settings = request.app.state.settings
    _enforce_rate_limit(request, settings.chat_rate_limit_per_minute)

    thread_id = (payload.thread_id or "").strip() or f"thread-{uuid.uuid4().hex}"
    text = payload.message.strip()

    context = f"[Сегодня: {date.today().isoformat()}]"
    if payload.guest_name:
        context += f" [Гость: {payload.guest_name.strip()}]"

    started = time.perf_counter()
    try:
        result = await asyncio.wait_for(
            graph.ainvoke(
                {"messages": [HumanMessage(content=f"{context}\n{text}")]},
                {
                    "configurable": {"thread_id": thread_id},
                    "recursion_limit": MAX_ITERATIONS,
                    "callbacks": tracing_callbacks(),
                },
            ),
            timeout=settings.request_timeout_seconds,
        )
    except TimeoutError:
        raise HTTPException(
            status_code=504,
            detail="Агент не успел ответить. Попробуйте ещё раз или упростите вопрос.",
        ) from None
    except GraphRecursionError:
        raise HTTPException(
            status_code=422,
            detail="Слишком много шагов для одного запроса. Уточните, пожалуйста, вопрос.",
        ) from None
    except Exception as exc:  # noqa: BLE001 - ошибки Gemini/Qdrant
        logger.exception("Ошибка выполнения графа")
        text = str(exc)
        if "RESOURCE_EXHAUSTED" in text or "429" in text:
            match = re.search(r"retry in ([\d.]+)s", text) or re.search(
                r"'retryDelay': '(\d+)s'", text
            )
            wait = int(float(match.group(1))) if match else 60
            if wait > 300:
                detail = (
                    "Дневная квота Gemini для этой модели исчерпана (бесплатный тариф). "
                    "Смените GEMINI_SUPERVISOR_MODEL в .env, например на gemini-3.8-flash, "
                    "либо включите биллинг."
                )
            else:
                detail = (
                    "Лимит запросов к Gemini исчерпан. Приложение ограничивает вызовы "
                    f"моделей до {settings.llm_rate_limit_per_minute} в минуту; "
                    f"повторите примерно через {wait} с."
                )
            raise HTTPException(status_code=429, detail=detail) from exc
        raise HTTPException(
            status_code=502,
            detail=(
                "Агент не смог обработать запрос. Попробуйте ещё раз или переформулируйте вопрос."
            ),
        ) from exc

    elapsed_ms = int((time.perf_counter() - started) * 1000)
    return ChatResponse(
        reply=extract_reply(result),
        thread_id=thread_id,
        agents_used=extract_agents(result),
        elapsed_ms=elapsed_ms,
    )


@app.get("/api/history/{thread_id}", response_model=list[MessageOut])
async def history(thread_id: str, request: Request) -> list[MessageOut]:
    graph = request.app.state.graph
    if graph is None:
        raise HTTPException(status_code=503, detail="Граф не инициализирован.")
    snapshot = await graph.aget_state({"configurable": {"thread_id": thread_id}})
    messages = snapshot.values.get("messages", []) if snapshot and snapshot.values else []
    result: list[MessageOut] = []
    for message in messages:
        role = getattr(message, "type", "unknown")
        if role == "tool":
            continue
        # langgraph-supervisor добавляет служебные «Transferring back…» сообщения,
        # помеченные этим флагом, — гостю они не нужны.
        if getattr(message, "response_metadata", {}).get("__is_handoff_back"):
            continue
        content = strip_context_prefix(content_to_text(getattr(message, "content", ""))).strip()
        if not content:
            continue
        result.append(
            MessageOut(
                role={"human": "user", "ai": "assistant"}.get(role, role),
                name=getattr(message, "name", None),
                content=content,
            )
        )
    return result


# ---------------------------------------------------------------------------
# Данные отеля
# ---------------------------------------------------------------------------
@app.get("/api/health")
async def health(request: Request) -> dict[str, Any]:
    settings = request.app.state.settings
    graph_ready = request.app.state.graph is not None
    return {
        "status": "ok" if graph_ready else "degraded",
        "orchestrator": settings.orchestrator,
        "models": {
            "supervisor": settings.supervisor_model,
            "subagent": settings.subagent_model,
            "embedding": settings.embedding_model,
        },
        "llm_rate_limit_per_minute": settings.llm_rate_limit_per_minute,
        "graph_ready": graph_ready,
        "graph_error": request.app.state.graph_error,
        "tracing_enabled": settings.tracing_enabled,
        "database": request.app.state.db_stats,
        "rag": request.app.state.rag_status,
    }


@app.get("/api/rooms")
async def rooms(
    status: str | None = None,
    room_type: str | None = Query(default=None, alias="type"),
):
    return list_rooms(status=status, room_type=room_type)


@app.get("/api/bookings")
async def bookings(
    guest_name: str | None = None,
    status: str | None = None,
    limit: int = Query(default=50, ge=1, le=200),
):
    return list_bookings(guest_name=guest_name, status=status, limit=limit)


@app.get("/api/bookings/{booking_id}")
async def booking_detail(booking_id: str):
    booking = get_booking(booking_id)
    if booking is None:
        raise HTTPException(status_code=404, detail=f"Бронь {booking_id} не найдена")
    return booking


@app.get("/api/stats")
async def stats():
    return db_stats()


@app.post("/api/admin/reindex")
async def reindex(
    request: Request,
    force: bool = False,
    x_admin_token: str | None = Header(default=None, alias="X-Admin-Token"),
):
    settings = request.app.state.settings
    if not settings.admin_token:
        raise HTTPException(
            status_code=403,
            detail="Админ-эндпоинт отключён. Задайте ADMIN_TOKEN в .env и передайте X-Admin-Token.",
        )
    if not secrets.compare_digest(x_admin_token or "", settings.admin_token):
        raise HTTPException(status_code=403, detail="Неверный или отсутствующий X-Admin-Token.")
    try:
        result = await asyncio.to_thread(ingest, force)
    except Exception:  # noqa: BLE001
        logger.exception("Переиндексация не удалась")
        raise HTTPException(
            status_code=502,
            detail="Ошибка индексации. Подробности в логе сервера.",
        ) from None
    request.app.state.rag_status = await asyncio.to_thread(rag_status)
    return result


# ---------------------------------------------------------------------------
# Статика (простой чат без сборки)
# ---------------------------------------------------------------------------
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/", include_in_schema=False)
async def index():
    page = STATIC_DIR / "index.html"
    if page.exists():
        return FileResponse(page)
    return JSONResponse({"detail": "UI не найден", "docs": "/docs"})
