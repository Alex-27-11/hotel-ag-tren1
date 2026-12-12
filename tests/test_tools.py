from __future__ import annotations

import json
from datetime import date, timedelta

import pytest

from app import tools
from app.rag import RagNotReady


def _days(offset: int) -> str:
    return (date.today() + timedelta(days=offset)).isoformat()


def _payload(raw: str) -> dict:
    return json.loads(raw)


def test_check_room_availability_tool(temp_db):
    result = _payload(
        tools.check_room_availability.invoke(
            {
                "check_in": _days(20),
                "check_out": _days(22),
                "room_type": "Deluxe",
                "guests": 2,
            }
        )
    )
    assert result["ok"] is True
    ids = {room["room_id"] for room in result["data"]["rooms"]}
    assert "201" in ids
    assert all(room["currency"] == "RUB" for room in result["data"]["rooms"])


def test_create_booking_tool_returns_currency(temp_db):
    result = _payload(
        tools.create_booking.invoke(
            {
                "guest_name": "Иван Петров",
                "room_id": "201",
                "check_in": _days(30),
                "check_out": _days(32),
                "guests": 2,
                "guest_email": "ivan@example.com",
                "notes": "тихий номер",
            }
        )
    )
    assert result["ok"] is True
    booking = result["data"]["booking"]
    assert booking["currency"] == "RUB"
    assert booking["total_price"] == 2 * 16000


def test_create_booking_tool_reports_business_error(temp_db):
    result = _payload(
        tools.create_booking.invoke(
            {
                "guest_name": "Иван Петров",
                "room_id": "302",  # на ремонте
                "check_in": _days(30),
                "check_out": _days(32),
                "guests": 1,
                "guest_email": "",
                "notes": "",
            }
        )
    )
    assert result["ok"] is False
    assert "302" in result["error"]


def test_get_and_find_bookings_tools(temp_db):
    found = _payload(tools.find_guest_bookings.invoke({"guest_name": "John"}))
    assert found["ok"] is True
    assert [item["booking_id"] for item in found["data"]["bookings"]] == ["B001"]

    missing = _payload(tools.get_booking.invoke({"booking_id": "B999"}))
    assert missing["ok"] is False


def test_retrieve_hotel_info_tool_formats_hits(monkeypatch):
    hits = [
        {
            "text": "Заезд с 14:00",
            "source": "01_policies.md",
            "section": "Заезд и выезд",
            "score": 0.91,
        }
    ]
    monkeypatch.setattr(tools, "retrieve", lambda query, top_k=None: hits)

    result = _payload(tools.retrieve_hotel_info.invoke({"query": "во сколько заезд"}))
    assert result["ok"] is True
    assert "01_policies.md" in result["data"]["formatted"]
    assert "Заезд с 14:00" in result["data"]["formatted"]


def test_retrieve_hotel_info_tool_handles_missing_rag(monkeypatch):
    def broken(*args, **kwargs):
        raise RagNotReady("Коллекция не создана")

    monkeypatch.setattr(tools, "retrieve", broken)
    result = _payload(tools.retrieve_hotel_info.invoke({"query": "завтрак"}))
    assert result["ok"] is False
    assert "Коллекция не создана" in result["error"]


def test_retrieve_hotel_info_tool_reports_no_relevant_hits(monkeypatch):
    """После порога релевантности хитов может не остаться — это ответ, а не ошибка."""
    monkeypatch.setattr(tools, "retrieve", lambda query, top_k=None: [])

    result = _payload(tools.retrieve_hotel_info.invoke({"query": "оформление визы в Японию"}))

    assert result["ok"] is True
    assert "ничего не найдено" in result["data"]["formatted"].lower()
    assert result["data"]["results"] == []


def test_recommend_places_tool():
    result = _payload(tools.recommend_places.invoke({"category": "restaurants"}))
    assert result["ok"] is True
    assert "restaurants" in result["data"]

    everything = _payload(tools.recommend_places.invoke({"category": "all"}))
    assert set(everything["data"]) == {"restaurants", "tours", "transport", "family"}

    bad = _payload(tools.recommend_places.invoke({"category": "spa"}))
    assert bad["ok"] is False


@pytest.mark.parametrize("category", ["", "all", "все"])
def test_recommend_places_all_aliases(category):
    result = _payload(tools.recommend_places.invoke({"category": category}))
    assert result["ok"] is True
