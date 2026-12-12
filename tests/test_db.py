from __future__ import annotations

from datetime import date, timedelta

import pytest

from app.db import BookingError


def _days(offset: int) -> str:
    return (date.today() + timedelta(days=offset)).isoformat()


def test_seed_counts_and_currency(temp_db):
    db, counts = temp_db
    assert counts == {"rooms": 8, "bookings": 4}

    rooms = db.list_rooms()
    assert len(rooms) == 8
    assert {room["currency"] for room in rooms} == {"RUB"}
    assert {room["type"] for room in rooms} == {"Standard", "Deluxe", "Family", "Suite"}

    booking = db.get_booking("B001")
    assert booking is not None
    assert booking["currency"] == "RUB"
    assert booking["nights"] > 0


def test_seed_dates_stay_relevant(temp_db):
    db, _ = temp_db
    today = date.today().isoformat()
    for booking in db.list_bookings(limit=200):
        assert abs((date.fromisoformat(booking["check_in"]) - date.today()).days) <= 30
        assert abs((date.fromisoformat(booking["check_out"]) - date.today()).days) <= 30
        if booking["status"] == "checked_in":
            # Гость в отеле именно сегодня, а не «после выезда».
            assert booking["check_in"] <= today < booking["check_out"]


def test_availability_excludes_maintenance_and_respects_capacity(temp_db):
    db, _ = temp_db
    start, end = _days(20), _days(22)

    rooms = db.find_available_rooms(start, end)
    ids = {room["room_id"] for room in rooms}
    assert "302" not in ids  # maintenance
    assert all(room["nights"] == 2 for room in rooms)
    assert all(room["currency"] == "RUB" for room in rooms)

    for_five = db.find_available_rooms(start, end, guests=5)
    assert for_five == []


def test_create_booking_calculates_totals_and_ids(temp_db):
    db, _ = temp_db
    booking = db.create_booking("Иван Петров", "201", _days(30), _days(33), guests=2)

    assert booking["booking_id"] == "B005"
    assert booking["nights"] == 3
    assert booking["total_price"] == 3 * 16000
    assert booking["currency"] == "RUB"
    assert booking["status"] == "confirmed"

    second = db.create_booking("Пётр Иванов", "102", _days(30), _days(31), guests=1)
    assert second["booking_id"] == "B006"


def test_overlapping_booking_is_rejected(temp_db):
    db, _ = temp_db
    db.create_booking("Иван Петров", "201", _days(30), _days(33), guests=1)
    with pytest.raises(BookingError):
        db.create_booking("Пётр Иванов", "201", _days(31), _days(32), guests=1)


def test_compact_dates_are_rejected(temp_db):
    """Регресс: «20261210» раньше проходил валидацию и ломал проверку пересечений."""
    db, _ = temp_db
    compact_in = (date.today() + timedelta(days=30)).strftime("%Y%m%d")
    compact_out = (date.today() + timedelta(days=33)).strftime("%Y%m%d")

    with pytest.raises(BookingError, match="YYYY-MM-DD"):
        db.create_booking("Иван Петров", "201", compact_in, compact_out, guests=1)

    # И та же ошибка при проверке доступности — сравнение дат не должно идти строками.
    with pytest.raises(BookingError, match="YYYY-MM-DD"):
        db.find_available_rooms(compact_in, compact_out)


def test_validate_dates_rules(temp_db):
    db, _ = temp_db
    with pytest.raises(BookingError, match="позже"):
        db.create_booking("Иван Петров", "201", _days(10), _days(10))
    with pytest.raises(BookingError, match="прошлом"):
        db.create_booking("Иван Петров", "201", _days(-3), _days(1))
    with pytest.raises(BookingError, match="имя"):
        db.create_booking("", "201", _days(10), _days(11))


def test_modify_booking_ignores_its_own_dates(temp_db):
    db, _ = temp_db
    booking = db.create_booking("Иван Петров", "201", _days(10), _days(13), guests=1)

    # Сдвиг на день не должен считаться пересечением с самим собой.
    moved = db.update_booking(booking["booking_id"], check_in=_days(11), check_out=_days(14))
    assert moved["check_in"] == _days(11)
    assert moved["check_out"] == _days(14)
    assert moved["nights"] == 3

    db.create_booking("Пётр Иванов", "201", _days(20), _days(22), guests=1)
    with pytest.raises(BookingError, match="занят"):
        db.update_booking(booking["booking_id"], check_in=_days(20), check_out=_days(21))


def test_cancel_and_terminal_statuses(temp_db):
    db, _ = temp_db
    booking = db.create_booking("Иван Петров", "201", _days(10), _days(12), guests=1)
    assert db.cancel_booking(booking["booking_id"])["status"] == "cancelled"

    with pytest.raises(BookingError, match="уже отменена"):
        db.cancel_booking(booking["booking_id"])
    with pytest.raises(BookingError, match="изменить нельзя"):
        db.update_booking(booking["booking_id"], guests=2)


def test_list_bookings_filters(temp_db):
    db, _ = temp_db
    by_name = db.list_bookings(guest_name="anna")
    assert [item["booking_id"] for item in by_name] == ["B002"]

    confirmed = db.list_bookings(status="confirmed")
    assert all(item["status"] == "confirmed" for item in confirmed)
    assert "B003" in {item["booking_id"] for item in confirmed}
