# 🏨 Мультиагентный помощник отеля на LangGraph

[![CI](https://github.com/Alex-27-11/hotel-ag-tren1/actions/workflows/ci.yml/badge.svg)](https://github.com/Alex-27-11/hotel-ag-tren1/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-3DA639.svg)](LICENSE)

| Вопросы о правилах и парковке | Бронь и консьерж |
|---|---|
| ![Заезд, выезд и парковка для высокого фургона](docs/screenshot-1.png) | ![Бронирование Deluxe и досуг с детьми](docs/screenshot-2.png) |

> **English.** A production-shaped demo of a multi-agent hotel concierge on LangGraph:
> a supervisor routes a guest message between a booking agent (SQLite), an info agent
> (hybrid RAG over Qdrant: dense + BM25/RRF + LLM reranker) and a concierge agent.
> FastAPI backend with a dependency-free chat UI, persistent dialogue memory, rate
> limiting, 79 offline tests, CI and Docker. Quick start: install `requirements.txt`,
> copy `.env.example` to `.env`, fill the Gemini/Qdrant keys, then
> `uvicorn main:app --port 8000`. The full documentation below is in Russian.

Готовый к запуску проект: супервизор на **Gemini 3.5 Flash Lite** маршрутизирует запросы гостя
между тремя агентами, а те работают с **SQLite** (брони) и **Qdrant Cloud** (база знаний
об отеле). Эмбеддинги — **Gemini Embedding 1** (`gemini-embedding-001`), поиск — гибрид
**dense + BM25 + RRF**, реранк — **Gemini Decision 1** (`gemini-decision-1`).
API — **FastAPI**, интерфейс — лёгкий чат без сборки.

Скриншоты выше сняты на локальном запуске. Публичного демо нет: для работы нужны
ключ Gemini и кластер Qdrant Cloud, поэтому проект запускается локально или в Docker.

```
                             ┌────────────────────────────────────┐
   Гость ──HTTP──► FastAPI ─►│ Supervisor (gemini-3.5-flash-lite) │
                             └───────────────┬────────────────────┘
                      ┌──────────────────────┼──────────────────────┐
                     ▼                     ▼                     ▼
          ┌──────────────────┐  ┌──────────────────┐  ┌──────────────────┐
          │  Booking Agent   │  │    Info Agent    │  │ Concierge Agent  │
          │  gemini-3.1-     │  │  gemini-3.1-     │  │  gemini-3.1-     │
          │  flash-lite      │  │  flash-lite      │  │  flash-lite      │
          └────────┬─────────┘  └────────┬─────────┘  └────────┬─────────┘
                   │                     │                     │
             SQLite (rooms,        Qdrant + BM25           recommendations
             bookings)             + Decision 1 rerank           .json
```

## Что умеет

| Агент | Задачи | Инструменты |
|---|---|---|
| **Supervisor** | понимает намерение, выбирает агента, собирает финальный ответ | handoff-инструменты |
| **Booking Agent** | создать / изменить / отменить бронь, проверить свободные номера и цены | `check_room_availability`, `create_booking`, `get_booking`, `find_guest_bookings`, `modify_booking`, `cancel_booking` |
| **Info Agent (RAG)** | правила, заезд/выезд, Wi-Fi, два бассейна, спа, завтрак, парковка и EV, дети, животные, мероприятия, доступная среда, безопасность, сезонность, лояльность, FAQ | `retrieve_hotel_info` → Qdrant + BM25 + Decision 1 |
| **Concierge Agent** | рестораны рядом, экскурсии, транспорт, досуг с детьми | `recommend_places` |

Дополнительно: память диалога по `thread_id` с сохранением в SQLite, история сообщений,
простой веб-чат, переиндексация базы знаний по API, rate limiting, health-check.

## Стек

| Компонент | Версия / модель |
|---|---|
| Оркестрация | LangGraph 1.2 + `langgraph-supervisor` (`create_supervisor`) |
| LLM супервизора | `gemini-3.5-flash-lite` |
| LLM подагентов | `gemini-3.1-flash-lite` |
| Эмбеддинги | `gemini-embedding-001` (3072 измерения, косинус) |
| Гибридный поиск | dense + BM25, слияние Reciprocal Rank Fusion |
| Реранк | `gemini-decision-1` (Decision API, `v1beta`, тот же ключ Gemini) |
| SDK Gemini | `google-genai` 3.7.0 (Decision API появился в 3.2) |
| Векторная БД | Qdrant Cloud |
| Метаданные | SQLite (встроенный `sqlite3`) |
| Память диалога | SQLite (`langgraph-checkpoint-sqlite`) |
| API | FastAPI + Uvicorn |
| Наблюдаемость | Langfuse (опционально, `langfuse` 5.x) |
| Конфигурация | pydantic-settings + `.env` |
| Качество | pytest (79 тестов), ruff, GitHub Actions |

## Структура проекта

```
hotel-ag-tren/
├── main.py                     # FastAPI: lifespan, /api/chat, эндпоинты данных, статика
├── requirements.txt            # зафиксированные версии
├── requirements-dev.txt        # pytest, ruff, httpx
├── requirements.lock           # полный граф зависимостей
├── pyproject.toml              # настройки ruff и pytest
├── Dockerfile
├── docker-compose.yml
├── LICENSE                     # MIT
├── .github/workflows/ci.yml    # линтер + тесты на каждый push/PR
├── .env.example                # шаблон переменных окружения
├── docs/                       # скриншоты для README
├── tests/                      # 79 тестов без сети и без API-ключей
├── app/
│   ├── config.py               # Settings (pydantic-settings), ключи из .env
│   ├── db.py                   # SQLite: схема, сиды, availability, CRUD броней
│   ├── rag.py                  # чанкинг, embeddings, Qdrant, BM25+RRF, Decision 1
│   ├── tools.py                # @tool-функции для агентов
│   ├── agents.py               # промпты, модели, три ReAct-подагента
│   ├── graph.py                # сборка графа: create_supervisor + manual fallback
│   └── tracing.py              # опциональные колбэки Langfuse
├── data/
│   ├── seed/
│   │   ├── rooms.json          # моковые номера
│   │   └── bookings.json       # моковые брони
│   ├── hotel_info/             # 16 markdown-файлов, 250 чанков
│   │   ├── 00_profile.md       # канонические факты
│   │   ├── 01_policies.md … 15_services.md
│   │   └── 06_faq.md           # 70 вопросов
│   ├── eval/
│   │   ├── retrieval_cases.json # 60 кейсов (45 positive, 15 negative)
│   │   └── retrieval_hard.json  # 20 hard-subset кейсов
│   ├── concierge/
│   │   └── recommendations.json
│   ├── hotel.db                # создаётся автоматически
│   └── checkpoints.db          # история диалогов LangGraph
├── scripts/
│   ├── init_db.py              # инициализация SQLite + печать данных
│   ├── ingest_rag.py           # загрузка текстов в Qdrant
│   ├── eval_retrieval.py       # dense / hybrid / rerank + ablation
│   ├── smoke_test.py           # сквозной тест API и маршрутизации
│   ├── eval_routing.py         # оценка точности маршрутизации супервизора
│   └── check_models.py         # проверка доступных моделей Gemini
└── static/
    └── index.html              # чат-интерфейс (без React-сборки)
```

## Быстрый старт

### 1. Зависимости

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Linux/macOS:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Переменные окружения

Скопируйте `.env.example` в `.env` и заполните:

```env
GEMINI_API_KEY=...          # или GOOGLE_API_KEY — оба варианта поддерживаются
QDRANT_URL=https://....cloud.qdrant.io
QDRANT_API_KEY=...
```

Модели уже прописаны в значениях по умолчанию; при желании переопределите
`GEMINI_SUPERVISOR_MODEL`, `GEMINI_SUBAGENT_MODEL`, `GEMINI_EMBEDDING_MODEL`.
Все переменные читаются через `pydantic-settings` из `.env`, ключи — через
`os.getenv`-совместимый механизм (см. `app/config.py`).

### 3. SQLite и Qdrant

```powershell
python -m scripts.init_db          # создаст data/hotel.db и загрузит моковые данные
python -m scripts.ingest_rag       # создаст коллекцию и загрузит 250 чанков
```

Обе операции идемпотентны: при повторном запуске данные не дублируются.
При старте приложения `AUTO_INGEST=true` автоматически доиндексирует пустую коллекцию.

### 4. Запуск

```powershell
uvicorn main:app --reload --port 8000
```

- Чат: http://127.0.0.1:8000
- Swagger: http://127.0.0.1:8000/docs
- Health: http://127.0.0.1:8000/api/health

### 5. Проверка

```powershell
python -m scripts.smoke_test --wait 20 --pause 60
```

Скрипт проверяет health, номера, брони и прогоняет 4 LLM-сценария: создание брони,
её отмену, вопрос по RAG и рекомендацию консьержа. Код возврата: `0` — всё зелёное,
`1` — есть падения, `2` — часть сценариев пропущена из-за квоты (не «зелёный» прогон).


> Флаг `--pause 60` делает паузу между сценариями: бесплатный тариф Gemini разрешает 5 запросов в минуту, а один диалог тратит 2–4 запроса. Без паузы часть сценариев может быть пропущена с кодом 429.

Быстрая проверка без LLM:

```powershell
python -m scripts.smoke_test --skip-chat
```

Точность маршрутизации на 13 сценариях:

```powershell
python -m scripts.eval_routing --pause 60
```

Поиск и ablation (нужен поднятый индекс и ключ Gemini):

```powershell
python -m scripts.eval_retrieval                     # dense / hybrid / rerank
python -m scripts.eval_retrieval --cases data/eval/retrieval_hard.json
python -m scripts.eval_retrieval --modes rerank --min-prob 0.55
```

### 6. Тесты и линтер

Тесты не требуют сети, API-ключей и Qdrant — поднимают временную SQLite и используют
фейковый граф:

```powershell
pip install -r requirements-dev.txt
python -m pytest
ruff check .
```

### 7. Docker

```powershell
docker compose up --build
```

Сервис слушает `http://127.0.0.1:8000`, а `data/` монтируется снаружи, чтобы SQLite-база
и история диалогов переживали пересоздание контейнера.

## API

| Метод | Путь | Назначение |
|---|---|---|
| `POST` | `/api/chat` | сообщение гостю → ответ агента |
| `GET` | `/api/history/{thread_id}` | история диалога |
| `GET` | `/api/health` | статус графа, моделей, SQLite и Qdrant |
| `GET` | `/api/rooms?status=&type=` | номерной фонд |
| `GET` | `/api/bookings?guest_name=&status=` | список броней |
| `GET` | `/api/bookings/{id}` | бронь по номеру |
| `GET` | `/api/stats` | счётчики БД |
| `POST` | `/api/admin/reindex?force=true` | переиндексация Qdrant (нужен `X-Admin-Token`) |

`/api/chat` ограничен `CHAT_RATE_LIMIT_PER_MINUTE` запросами с одного IP в минуту.
Дополнительно все вызовы LLM (супервизор и подагенты) делят общий лимит
`LLM_RATE_LIMIT_PER_MINUTE` (по умолчанию 14) по скользящему окну в 60 секунд.
Админ-эндпоинт отключён, пока в `.env` не задан `ADMIN_TOKEN`; по умолчанию `force=false`
(то есть коллекция не пересоздаётся, если уже заполнена).

### Примеры запросов

```bash
curl -X POST http://127.0.0.1:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "Во сколько заезд и есть ли парковка?", "thread_id": "demo-1"}'
```

```bash
curl -X POST http://127.0.0.1:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "Забронируйте Deluxe с 2026-12-10 по 2026-12-13 на имя Иван Петров, 2 гостя", "thread_id": "demo-1"}'
```

```bash
curl "http://127.0.0.1:8000/api/bookings?guest_name=Иван"
```

Windows PowerShell (осторожно с кавычками — используйте `curl.exe`):

```powershell
curl.exe -X POST http://127.0.0.1:8000/api/chat `
  -H "Content-Type: application/json" `
  -d '{\"message\": \"Отмените бронь B005\", \"thread_id\": \"demo-1\"}'
```

Ответ `POST /api/chat`:

```json
{
  "reply": "Стандартное время заезда — с 14:00...",
  "thread_id": "demo-1",
  "agents_used": ["info_agent"],
  "elapsed_ms": 4210
}
```

## Как это устроено

1. **Маршрутизация.** По умолчанию граф собирается через
   `langgraph_supervisor.create_supervisor`: супервизор получает handoff-инструменты
   `transfer_to_booking_agent`, `transfer_to_info_agent`, `transfer_to_concierge_agent`
   и вызывает нужный. Альтернатива — `AGENT_ORCHESTRATOR=manual`: собственный узел-роутер
   на `with_structured_output` (полезно, если пакет `langgraph-supervisor` не подходит).
2. **Подагенты** — `langchain.agents.create_agent` (актуальный API LangChain 1.x) с узким
   набором инструментов и своим системным промптом. Они не общаются с гостем напрямую:
   результат возвращается супервизору, который формирует финальный ответ.
3. **Память.** `AsyncSqliteSaver` + `thread_id`: одно и то же значение `thread_id`
   продолжает диалог, история переживает перезапуск сервера (`CHECKPOINT_PATH`).
   Служебные handoff-сообщения отфильтровываются и не попадают в `/api/history`.
4. **RAG: три ступени.** Markdown-файлы режутся по `##`/`###` и абзацам
   (`RAG_CHUNK_SIZE=800`, `RAG_CHUNK_OVERLAP=100`); заголовок раздела входит и в
   эмбеддинг, и в промпт. Сначала dense-поиск в Qdrant (косинус) и BM25 по тем же
   чанкам идут параллельно, затем ранги сливаются через Reciprocal Rank Fusion
   (`RAG_CANDIDATES` кандидатов с каждого канала). Топ `RERANK_CANDIDATES=20`
   оценивает **Gemini Decision 1** одним запросом: на каждый фрагмент задаётся
   рубрика 0–4 («не относится» … «прямо и полно отвечает»), оценка нормируется
   в 0..1. Фрагменты ниже `RERANK_MIN_PROB` отбрасываются — это и есть честное
   «в базе нет ответа». Если Decision недоступен (квота/сеть), поиск откатывается
   на гибрид, поэтому чат не ломается. `RAG_MODE=dense|hybrid|hybrid_rerank`
   переключает ступени; dense-порог `RAG_MIN_SCORE` остаётся для отладки и ablation.
   Эмбеддинги и Decision проходят через `TokenWindowRateLimiter`: Embedding —
   100 RPM / 30k TPM / 1k RPD, Decision — 200 RPM / 50k TPM / 10k RPD (Free Tier).
   Коллекция хранит `sha256`-отпечаток текстов: если markdown-файлы изменились,
   при старте (или при `ingest`) индекс пересобирается автоматически, без `--force`.
5. **Брони.** Доступность считается по пересечению дат с активными бронями
   (`confirmed`, `checked_in`) и статусу номера (`maintenance` исключает номер).
   Даты — строго ISO `YYYY-MM-DD` (`strptime`, а не `fromisoformat`: иначе SQL-сравнение
   строк даёт ложные пересечения). Цены и валюта (`currency`) приходят из БД, в моковых
   данных всё в рублях.
6. **Валидация.** Все инструменты возвращают JSON `{"ok": true|false}`; ошибки
   (занятый номер, неверные даты, неизвестная бронь) не роняют граф, а объясняются гостю.

## Конфигурация

| Переменная | По умолчанию | Описание |
|---|---|---|
| `GEMINI_API_KEY` / `GOOGLE_API_KEY` | — | ключ Gemini (обязателен) |
| `GEMINI_SUPERVISOR_MODEL` | `gemini-3.5-flash-lite` | модель супервизора |
| `GEMINI_SUBAGENT_MODEL` | `gemini-3.1-flash-lite` | модель подагентов |
| `GEMINI_EMBEDDING_MODEL` | `gemini-embedding-001` | модель эмбеддингов |
| `EMBEDDING_DIM` | `3072` | размерность векторов |
| `EMBEDDING_RPM` / `EMBEDDING_TPM` / `EMBEDDING_RPD` | `100` / `30000` / `1000` | лимиты Gemini Embedding 1 (Free Tier); `0` — выключить |
| `LLM_RATE_LIMIT_PER_MINUTE` | `14` | общий лимит вызовов LLM за скользящую минуту, `0` — выключить |
| `QDRANT_URL` | — | URL кластера Qdrant Cloud |
| `QDRANT_API_KEY` | — | ключ Qdrant |
| `QDRANT_COLLECTION` | `hotel_info` | имя коллекции |
| `RAG_TOP_K` | `4` | сколько фрагментов отдавать агенту |
| `RAG_CHUNK_SIZE` / `RAG_CHUNK_OVERLAP` | `800` / `100` | размер чанка и перекрытие |
| `RAG_MODE` | `hybrid_rerank` | `dense`, `hybrid` или `hybrid_rerank` |
| `RAG_CANDIDATES` | `30` | кандидатов с каждого канала до RRF |
| `RAG_MIN_SCORE` | `0.70` | порог косинуса для dense/hybrid; `0` — выключить |
| `RAG_BM25_MIN_SCORE` | `8.0` | порог BM25 в гибриде |
| `RERANK_MODEL` | `gemini-decision-1` | модель Decision API (тот же ключ Gemini) |
| `RERANK_CANDIDATES` | `20` | сколько фрагментов оценивает Decision |
| `RERANK_MIN_PROB` | `0.50` | порог нормированной оценки Decision |
| `RERANK_SNIPPET_CHARS` | `400` | сколько символов фрагмента идёт в Decision |
| `RERANK_BATCH_SIZE` | `20` | вопросов-рубрик в одном запросе Decision |
| `RERANK_BLEND` | `0.8` | итог: `0.8·Decision + 0.2·RRF`; `1.0` — только Decision |
| `RERANK_RPM` / `RERANK_TPM` / `RERANK_RPD` | `200` / `50000` / `10000` | лимиты Gemini Decision 1 (Free Tier); `0` — выключить |
| `AUTO_INGEST` | `true` | индексировать при старте, если коллекция пуста или тексты изменились |
| `AGENT_ORCHESTRATOR` | `supervisor` | `supervisor` или `manual` |
| `SQLITE_PATH` | `data/hotel.db` | путь к SQLite (относительный — от корня проекта) |
| `CHECKPOINT_PATH` | `data/checkpoints.db` | чекпойнты диалогов LangGraph |
| `REQUEST_TIMEOUT_SECONDS` | `180` | таймаут ответа агента |
| `CHAT_RATE_LIMIT_PER_MINUTE` | `30` | лимит `/api/chat` на IP, `0` — выключить |
| `ADMIN_TOKEN` | — | токен для `/api/admin/reindex`; пусто — эндпоинт отключён |
| `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` | — | ключи Langfuse; вместе с пакетом `langfuse` включают трассировку |
| `LANGFUSE_BASE_URL` | `https://cloud.langfuse.com` | адрес Langfuse (для self-hosted) |
| `CORS_ORIGINS` | localhost:5173/8000 | origins для фронтенда |

## Добавить нового агента

1. Создайте инструменты в `app/tools.py` (`@tool` + JSON-ответ).
2. Добавьте промпт и `create_agent(..., system_prompt=..., name="spa_agent")` в `app/agents.py`.
3. Включите агента в список `build_subagents()` и в `RouteDecision`/промпт супервизора
   (для ручного режима — ещё в `add_conditional_edges`).
4. Перезапустите сервер — `create_supervisor` сам создаст handoff-инструмент.

## Диагностика

| Симптом | Что делать |
|---|---|
| `404 model not found` | проверьте имя модели: `python -m scripts.check_models --decision` |
| `404` на `gemini-decision-1` | Decision API требует `google-genai>=3.2` и `v1beta`; обновите SDK: `uv pip install "google-genai>=3.2"` |
| `403 Forbidden` с HTML-страницей Google | это сетевой/региональный блок, а не ключ: проверьте VPN/прокси и доступ к `generativelanguage.googleapis.com` |
| `Gemini Decision недоступен` в логе | Decision вернул ошибку/квоту, поиск автоматически откатился на гибрид; проверьте `RERANK_MODEL` и квоты |
| `429 RESOURCE_EXHAUSTED` | квота Gemini исчерпана. Приложение уже ограничивает вызовы моделей до `LLM_RATE_LIMIT_PER_MINUTE` (14) в минуту; подождите минуту, проверьте дневную квоту или включите биллинг |
| `429` при индексации | у бесплатного тарифа эмбеддингов лимит 100 запросов/мин; `_embed` делает паузы и 5 ретраев, просто повторите `ingest_rag` |
| `503 UNAVAILABLE` | модель перегружена на стороне Google. Подождите или смените `GEMINI_SUPERVISOR_MODEL`/`GEMINI_SUBAGENT_MODEL` (например, на `gemini-3.1-flash-lite`) |
| Qdrant `401/403` | неверный `QDRANT_API_KEY` или URL без `https://` |
| Qdrant `handshake operation timed out` | кластер недоступен (например, приостановлен в Qdrant Cloud) — проверьте его статус в консоли |
| `RAG не готов` в `/api/health` | `python -m scripts.ingest_rag --force` |
| Ответ «нет информации» | проверьте, что тексты лежат в `data/hotel_info/*.md`; если тексты менялись, перезапустите сервер — отпечаток запустит переиндексацию |
| Агент отвечает старыми данными | индекс отстал от файлов: перезапуск сервера или `python -m scripts.ingest_rag --force` |
| `403` на `/api/admin/reindex` | задайте `ADMIN_TOKEN` в `.env` и передайте `X-Admin-Token` |
| `429 «Слишком много запросов»` | это rate limit приложения; уменьшите частоту или поднимите `CHAT_RATE_LIMIT_PER_MINUTE` |
| Пустой ответ / 502 | смотрите лог uvicorn: обычно это ошибка Gemini или таймаут |

## Дизайн-решения и компромиссы

- **Супервизор, а не один «умный» агент.** Разделение обязанностей даёт узкие промпты
  и предсказуемый набор инструментов. Цена — больше LLM-вызовов на диалог, поэтому
  на бесплатном тарифе включён `--pause` в smoke-тестах.
- **Два режима оркестрации.** `create_supervisor` — меньше кода и автоматические handoff;
  `manual` — полный контроль над роутером и независимость от пакета. Ручной режим
  отправляет подагенту всю историю, поэтому на длинных диалогах дороже по токенам.
- **JSON-ответы инструментов.** Ошибки бизнес-логики (`ok: false`) возвращаются модели,
  а не выбрасываются исключением: граф не падает, гость получает объяснение.
- **SQLite для метаданных и чекпойнтов.** Ноль инфраструктуры для демо, но нет
  горизонтального масштабирования и миграций «по-взрослому»; в продакшене — Postgres.
- **Qdrant Cloud, а не локальный Qdrant.** Не нужно поднимать ещё один контейнер;
  минус — зависимость от сети и квоты эмбеддингов при индексации.
- **Строгие даты.** Валидация через `strptime` закрывает класс ошибок, когда
  «20261210» проходил проверку и ломал SQL-сравнение строковых дат.
- **Почему гибрид, а не только dense.** Dense хорошо находит смысловые совпадения, но
  путает близкие темы (два бассейна, три ресторана, парковки). BM25 добавляет точные
  редкие слова и цифры, RRF объединяет два ранга без подбора весов. Это дешёвая
  страховка: дополнительные кандидаты не стоят ни одного LLM-вызова.
- **Почему Decision, а не «ещё один промпт».** `gemini-decision-1` за один запрос
  оценивает 20 фрагментов по рубрике и возвращает калиброванную оценку, а не свободный
  текст. Один вызов на вопрос (~3–5k токенов), без отдельного ключа: Decision API
  работает с тем же `GOOGLE_API_KEY` на `v1beta`. Минус — зависимость от ещё одной
  квоты и сети; поэтому есть fallback на гибрид.
- **Порог и отпечаток индекса.** `RERANK_MIN_PROB` отсекает «нет ответа» по оценке
  Decision, `RAG_MIN_SCORE` остаётся для dense/hybrid и ablation. `sha256`-отпечаток
  текстов убирает класс инцидентов «тексты обновили, а Qdrant остался со старыми».
- **Rate limiting в памяти процесса.** Отдельно ограничены HTTP-запросы на IP
  (`CHAT_RATE_LIMIT_PER_MINUTE`) и суммарные вызовы LLM (`LLM_RATE_LIMIT_PER_MINUTE`,
  скользящее окно 60 с). Достаточно для одного инстанса и демо; для нескольких реплик
  нужен Redis/шлюз.

## Наблюдаемость (Langfuse, опционально)

Трассировка не влияет на работу сервиса: если пакета нет или ключи не заданы,
`app/tracing.py` возвращает пустой список колбэков, и приложение отвечает как обычно.

```powershell
pip install langfuse
```

```env
LANGFUSE_PUBLIC_KEY=pk-lf-...
LANGFUSE_SECRET_KEY=sk-lf-...
LANGFUSE_BASE_URL=https://cloud.langfuse.com
```

После этого каждый запрос к `/api/chat` уходит в Langfuse отдельным трейсом: промпты
супервизора и подагентов, handoff-переходы, вызовы инструментов
(`check_room_availability`, `retrieve_hotel_info`, `recommend_places`), длительность
шагов и расход токенов. Статус виден в `/api/health` (`"tracing_enabled": true`).
Ключи читаются из `.env`; переменные окружения процесса имеют приоритет.

## Оценка качества

`scripts/eval_routing.py` прогоняет 13 сообщений гостя и проверяет, что запрос ушёл
профильному агенту (заезд, парковка, Wi-Fi, отмена, бронь, отмена брони, рестораны,
экскурсии, транспорт, дети). Скрипт печатает точность и возвращает ненулевой код при
ошибках — его можно добавить в CI с платным ключом.

`scripts/eval_retrieval.py` измеряет сам поиск на 60 кейсах: 45 положительных
(включая multi-hop через `expect_all`) и 15 негативных «в базе нет ответа».
Скрипт прогоняет один и тот же набор в режимах `dense`, `bm25`, `hybrid` и `rerank`
(по умолчанию — `dense`, `hybrid`, `rerank`):

| Режим | Что делает | Зачем |
|---|---|---|
| `dense` | только косинус Gemini Embedding | базовый уровень |
| `bm25` | только BM25 | лексический baseline, работает без API |
| `hybrid` | dense + BM25, слияние RRF | ловит точные слова и цифры |
| `rerank` | гибрид + Gemini Decision 1 | различает близкие темы и отсекает «нет ответа» |

Метрики: `recall@20` — попал ли ответ в пул кандидатов; `hit@4` — попал ли он в
четыре фрагмента, которые видит LLM; `MRR@4` — насколько высоко стоит правильный
фрагмент; `FP` — сколько негативных вопросов получили ложный ответ. Multi-hop кейс
считается закрытым только когда в топ попали все его факты.

### Результаты ablation (08.12.2026)

Основной набор, 60 кейсов (45 positive, 15 negative):

| Режим | recall@20 | hit@4 | MRR@4 | FP |
|---|---:|---:|---:|---:|
| `dense` | 98% | 98% | 0.92 | 10/15 |
| `hybrid` | 100% | 98% | 0.91 | 10/15 |
| `hybrid + Decision` | 100% | 98% | 0.91 | **6/15** |

Hard-subset, 20 перефразированных кейсов:

| Режим | recall@20 | hit@4 | MRR@4 | FP |
|---|---:|---:|---:|---:|
| `dense` | 100% | 100% | 0.93 | 0 |
| `hybrid` | 100% | 95% | 0.85 | 0 |
| `hybrid + Decision` | 100% | 100% | **0.94** | 0 |

Что видно:
- На основном наборе dense уже силён: FAQ-разделы почти дословно повторяют вопросы,
  поэтому hit@4 у всех режимов 98%. Главный эффект Decision — отсечка негативов:
  **10 → 6 ложных ответов**.
- Hybrid вытягивает recall до 100% (находит то, что dense пропустил), но на
  перефразированных вопросах теряет MRR: BM25 поднимает лексически похожие, но
  не самые точные разделы.
- На hard-subset Decision возвращает **MRR 0.94** и не пропускает ни одного
  ответа; dense — 0.93, hybrid — 0.85. Именно здесь видно, зачем нужен реранк.
- Абсолютные цифры скромнее «идеальной» таблицы 62/78/91: корпус на 250 чанков
  с FAQ-дублями слишком дружелюбен к dense. Для более контрастной ablation нужен
  корпус без повторов вопросов; текущие цифры честные и воспроизводимые.

Сырые результаты: [ablation_final.json](data/eval/ablation_final.json) и
[hard_ablation_final.json](data/eval/hard_ablation_final.json).

Отдельный [retrieval_hard.json](data/eval/retrieval_hard.json) — 20 перефразированных
вопросов без дословных совпадений с FAQ и близкие пары тем (зимнее купание, устрицы
в понедельник, высокий фургон, ребёнок в спа). Именно на нём видно, зачем нужны
гибрид и реранк: на общем наборе dense уже силён из-за FAQ-дублей.
Для калибровки: чистый BM25 без эмбеддингов даёт на hard-subset **hit@4 = 75%**
(15 из 20) — остальное добирают dense и Decision. Эту строку можно перепроверить
без ключа Gemini:

```powershell
python -m scripts.eval_retrieval --cases data/eval/retrieval_hard.json --modes bm25
```

Контрольный замер BM25 (локально, без Gemini):

| Набор | hit@4 | MRR@4 | ложных ответов |
|---|---:|---:|---:|
| основной, 60 кейсов | 91% | 0.81 | 1 из 15 |
| hard-subset, 20 кейсов | 75% | 0.55 | — |

Строки `dense` / `hybrid` / `rerank` печатает та же команда с ключом Gemini;
сырые метрики сохраняются в `data/eval/*.json` для сравнения прогонов.

Базовые юнит- и API-тесты (`pytest`, 79 штук) работают без сети и ключей.

## Демо-вопросы «до/после»

Пять вопросов, на которых близкие темы проверяют поиск (формулировки специально
не совпадают с FAQ):

| Вопрос гостя | Что легко перепутать | Правильный ответ базы |
|---|---|---|
| Где поплавать зимой? | открытый бассейн на крыше закрыт с 15 октября | крытый бассейн в спа, 10:00–22:00, дети с 6 лет в семейные часы |
| Какой ресторан закрыт в понедельник? | «Соль» и «Причал» | «Соль» закрыта, работает «Причал» |
| У нас фургон 2,4 м, где припарковаться? | подземная парковка с высотой 2,0 м | наземная площадка для высоких автомобилей |
| Ребёнку 3 года, можно в крытый бассейн? | «Бассейны для детей» без возрастной границы | нельзя, крытый бассейн — с 6 лет |
| Бесплатный ли поздний выезд в Standard? | Suite, где выезд до 14:00 бесплатен | в Standard бесплатного нет: 50% до 18:00, дальше полная ночь |

Для ручной проверки:

```powershell
python -m scripts.eval_retrieval --cases data/eval/retrieval_hard.json --modes dense rerank --verbose
```

## Ограничения моковой версии

- SQLite — файл в репозитории, без «взрослых» миграций; под высокой нагрузкой
  запись сериализуется (`BEGIN IMMEDIATE`), но это не замена Postgres.
- API не защищён пользовательской авторизацией: `/api/chat` открыт, `/api/admin/reindex`
  закрыт токеном. Не выставляйте демо в интернет без прокси и лимитов.
- Цены и валюта — моковые, в рублях (`currency` в БД); меняются в
  `data/seed/rooms.json` и `data/hotel_info/03_rooms.md`.
- Проверка оплаты, реальные API отеля и авторизация гостей не реализованы — это каркас,
  который легко наращивать.
- На бесплатном тарифе Gemini действуют минутные и дневные квоты. Приложение
  ограничивает суммарные вызовы моделей до 14 в минуту (`LLM_RATE_LIMIT_PER_MINUTE`);
  если `gemini-3.5-flash-lite` или `gemini-3.1-flash-lite` всё равно вернули 429,
  подождите минуту, проверьте дневную квоту или смените модель в `.env`.
- Decision API — отдельная квота. Если он вернул 429/503/403, поиск откатывается
  на гибрид и продолжает отвечать; в логе будет `Gemini Decision недоступен`.
  Для стабильного реранка нужен биллинг или запас по квоте.
- Лимитеры Embedding 1 и Decision 1 считают RPM, TPM и RPD по скользящему окну
  (`TokenWindowRateLimiter`). Минутные лимиты блокируют вызов, дневные — сразу
  дают понятную ошибку/fallback, а не спят сутки. Значения Free Tier:
  Embedding — 100 / 30 000 / 1 000, Decision — 200 / 50 000 / 10 000
  ([docs](https://ai.google.dev/gemini-api/docs/rate-limits)).
  На платном Tier 1 поднимите их в `.env` (Decision: 4 500 / 3 000 000 / 150 000).
- Индексация 250 чанков — это ~16 запросов эмбеддингов; на Free Tier возможен 429,
  `_embed` делает паузы и до 5 ретраев, поэтому первый `ingest_rag` может занять
  несколько минут.

