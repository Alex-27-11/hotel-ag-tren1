from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage

import main
from app.config import get_settings


class FakeSnapshot:
    def __init__(self, values):
        self.values = values


class FakeGraph:
    async def ainvoke(self, state, config):
        return {
            "messages": [
                *state["messages"],
                AIMessage(content="Здравствуйте! Чем помочь?", name="info_agent"),
            ]
        }

    async def aget_state(self, config):
        return FakeSnapshot(
            {
                "messages": [
                    HumanMessage(content="[Сегодня: 2026-11-13] [Гость: Иван]\nПривет"),
                    AIMessage(content="Здравствуйте!"),
                    AIMessage(
                        content="Transferring back to supervisor",
                        name="booking_agent",
                        response_metadata={"__is_handoff_back": True},
                    ),
                ]
            }
        )


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("SQLITE_PATH", str(tmp_path / "api.db"))
    monkeypatch.setenv("CHECKPOINT_PATH", str(tmp_path / "checkpoints.db"))
    monkeypatch.setenv("ADMIN_TOKEN", "test-admin-token")
    monkeypatch.setenv("CHAT_RATE_LIMIT_PER_MINUTE", "100")
    get_settings.cache_clear()

    fake_graph = FakeGraph()
    monkeypatch.setattr(main, "build_graph", lambda checkpointer=None: fake_graph)
    monkeypatch.setattr(main, "ensure_rag_ready", lambda: {"ready": True, "points": 39})
    monkeypatch.setattr(main, "rag_status", lambda: {"ready": True, "points": 39})
    main._rate_buckets.clear()

    with TestClient(main.app) as test_client:
        yield test_client

    main._rate_buckets.clear()
    get_settings.cache_clear()


def test_root_serves_chat_ui(client):
    page = client.get("/")
    assert page.status_code == 200
    assert "Морская Гавань" in page.text
    assert client.get("/static/index.html").status_code == 200


def test_health_is_ok(client):
    response = client.get("/api/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["graph_ready"] is True
    assert data["rag"]["ready"] is True


def test_rooms_and_bookings(client):
    rooms = client.get("/api/rooms").json()
    assert len(rooms) == 8

    deluxe = client.get("/api/rooms", params={"type": "deluxe"}).json()
    assert {room["type"] for room in deluxe} == {"Deluxe"}

    bookings = client.get("/api/bookings").json()
    assert len(bookings) == 4
    assert bookings[0]["currency"] == "RUB"

    john = client.get("/api/bookings", params={"guest_name": "john"}).json()
    assert [item["booking_id"] for item in john] == ["B001"]

    assert client.get("/api/bookings/B999").status_code == 404
    assert client.get("/api/stats").json()["rooms"] == 8


def test_chat_returns_reply_and_agents(client):
    response = client.post("/api/chat", json={"message": "Во сколько заезд?"})
    assert response.status_code == 200
    data = response.json()
    assert data["reply"] == "Здравствуйте! Чем помочь?"
    assert data["agents_used"] == ["info_agent"]
    assert data["thread_id"].startswith("thread-")
    assert data["elapsed_ms"] >= 0

    again = client.post(
        "/api/chat",
        json={"message": "А бассейн?", "thread_id": data["thread_id"], "guest_name": "Иван"},
    )
    assert again.json()["thread_id"] == data["thread_id"]


def test_history_strips_service_prefix_and_handoffs(client):
    history = client.get("/api/history/demo").json()
    assert history[0] == {"role": "user", "name": None, "content": "Привет"}
    assert history[1]["role"] == "assistant"
    assert all("Transferring back" not in item["content"] for item in history)
    assert len(history) == 2


def test_chat_returns_503_without_graph(client):
    original = main.app.state.graph
    main.app.state.graph = None
    try:
        response = client.post("/api/chat", json={"message": "Привет"})
    finally:
        main.app.state.graph = original
    assert response.status_code == 503


def test_chat_rate_limit(client):
    main.app.state.settings.chat_rate_limit_per_minute = 1
    main._rate_buckets.clear()

    assert client.post("/api/chat", json={"message": "раз"}).status_code == 200
    assert client.post("/api/chat", json={"message": "два"}).status_code == 429


def test_admin_reindex_requires_token(client, monkeypatch):
    calls = {}

    def fake_ingest(force=False):
        calls["force"] = force
        return {"status": "indexed", "force": force}

    monkeypatch.setattr(main, "ingest", fake_ingest)

    assert client.post("/api/admin/reindex").status_code == 403
    assert client.post("/api/admin/reindex", headers={"X-Admin-Token": "wrong"}).status_code == 403

    response = client.post("/api/admin/reindex", headers={"X-Admin-Token": "test-admin-token"})
    assert response.status_code == 200
    # По умолчанию НЕ пересоздаём коллекцию
    assert calls["force"] is False
    assert response.json()["status"] == "indexed"


def test_admin_reindex_disabled_without_token(client):
    main.app.state.settings.admin_token = ""
    response = client.post("/api/admin/reindex", headers={"X-Admin-Token": ""})
    assert response.status_code == 403
    assert "отключён" in response.json()["detail"]
