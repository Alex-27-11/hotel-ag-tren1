"""SQLite-слой: схема, моковые данные и операции с бронями.

База создаётся автоматически при первом запуске и наполняется данными из
``data/seed/rooms.json`` и ``data/seed/bookings.json``.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

from app.config import BASE_DIR, get_settings

logger = logging.getLogger(__name__)

SEED_DIR = BASE_DIR / "data" / "seed"

BLOCKED_ROOM_STATUSES = ("maintenance", "out_of_service")
DEFAULT_CURRENCY = "RUB"

SCHEMA = """
CREATE TABLE IF NOT EXISTS rooms (
    room_id   TEXT PRIMARY KEY,
    type      TEXT NOT NULL,
    price     REAL NOT NULL,
    currency  TEXT NOT NULL DEFAULT 'RUB',
    capacity  INTEGER NOT NULL,
    status    TEXT NOT NULL DEFAULT 'available',
    floor     INTEGER,
    view      TEXT,
    bed       TEXT
);

CREATE TABLE IF NOT EXISTS bookings (
    booking_id  TEXT PRIMARY KEY,
    guest_name  TEXT NOT NULL,
    guest_email TEXT NOT NULL DEFAULT '',
    room_id     TEXT NOT NULL REFERENCES rooms(room_id),
    check_in    TEXT NOT NULL,
    check_out   TEXT NOT NULL,
    guests      INTEGER NOT NULL DEFAULT 1,
    status      TEXT NOT NULL DEFAULT 'confirmed',
    notes       TEXT NOT NULL DEFAULT '',
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_bookings_room  ON bookings(room_id);
CREATE INDEX IF NOT EXISTS idx_bookings_dates ON bookings(check_in, check_out);
CREATE INDEX IF NOT EXISTS idx_bookings_guest ON bookings(guest_name);
"""


class BookingError(Exception):
    """Ожидаемая ошибка бизнес-логики бронирования (показывается гостю)."""


def _db_path() -> Path:
    path = Path(get_settings().sqlite_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


@contextmanager
def get_connection() -> Iterator[sqlite3.Connection]:
    conn = sqlite3.connect(str(_db_path()), timeout=15)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _migrate(conn: sqlite3.Connection) -> None:
    """Догоняющие миграции для баз, созданных предыдущими версиями."""
    room_columns = {row["name"] for row in conn.execute("PRAGMA table_info(rooms)")}
    if "currency" not in room_columns:
        conn.execute(
            f"ALTER TABLE rooms ADD COLUMN currency TEXT NOT NULL DEFAULT '{DEFAULT_CURRENCY}'"
        )
        logger.info("Миграция: добавлена колонка rooms.currency")


def _seed_bookings(raw: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Разворачивает относительные даты сидов в конкретные, чтобы демо не протухало.

    В ``bookings.json`` даты заданы смещениями в днях от сегодняшнего дня:
    ``check_in_offset_days`` / ``check_out_offset_days``. Если в файле указаны
    готовые ``check_in``/``check_out``, они используются как есть.
    """
    today = date.today()
    bookings: list[dict[str, Any]] = []
    for item in raw:
        item = dict(item)
        for field in ("check_in", "check_out"):
            offset = item.pop(f"{field}_offset_days", None)
            if offset is not None:
                item[field] = (today + timedelta(days=int(offset))).isoformat()
        bookings.append(item)
    return bookings


def init_db(reset: bool = False) -> dict[str, int]:
    """Создаёт таблицы и наполняет их моковыми данными при первом запуске."""
    with get_connection() as conn:
        if reset:
            conn.executescript("DROP TABLE IF EXISTS bookings; DROP TABLE IF EXISTS rooms;")
        conn.executescript(SCHEMA)
        _migrate(conn)

        rooms_count = conn.execute("SELECT COUNT(*) FROM rooms").fetchone()[0]
        if rooms_count == 0:
            rooms = json.loads((SEED_DIR / "rooms.json").read_text(encoding="utf-8"))
            conn.executemany(
                """
                INSERT INTO rooms (
                    room_id, type, price, currency, capacity, status, floor, view, bed
                )
                VALUES (
                    :room_id, :type, :price, :currency, :capacity, :status, :floor, :view, :bed
                )
                """,
                rooms,
            )
            logger.info("Загружено номеров: %s", len(rooms))

        bookings_count = conn.execute("SELECT COUNT(*) FROM bookings").fetchone()[0]
        if bookings_count == 0:
            bookings = _seed_bookings(
                json.loads((SEED_DIR / "bookings.json").read_text(encoding="utf-8"))
            )
            now = datetime.now(UTC).isoformat(timespec="seconds")
            conn.executemany(
                """
                INSERT INTO bookings (
                    booking_id, guest_name, guest_email, room_id, check_in, check_out,
                    guests, status, notes, created_at, updated_at
                ) VALUES (
                    :booking_id, :guest_name, :guest_email, :room_id, :check_in, :check_out,
                    :guests, :status, :notes, :created_at, :created_at
                )
                """,
                [{**item, "created_at": now} for item in bookings],
            )
            logger.info("Загружено броней: %s", len(bookings))

        return {
            "rooms": conn.execute("SELECT COUNT(*) FROM rooms").fetchone()[0],
            "bookings": conn.execute("SELECT COUNT(*) FROM bookings").fetchone()[0],
        }


def _parse_date(value: str, field: str) -> date:
    # strptime, а не date.fromisoformat: последний в Python 3.11+ принимает
    # «20261210», а SQL-сравнение дат в БД идёт строками и требует ровно YYYY-MM-DD.
    try:
        return datetime.strptime((value or "").strip(), "%Y-%m-%d").date()
    except (AttributeError, TypeError, ValueError):
        raise BookingError(
            f"Некорректная дата «{value}» в поле {field}. Нужен формат YYYY-MM-DD."
        ) from None


def _validate_dates(check_in: str, check_out: str) -> tuple[date, date]:
    start = _parse_date(check_in, "check_in")
    end = _parse_date(check_out, "check_out")
    if end <= start:
        raise BookingError("Дата выезда должна быть позже даты заезда.")
    if start < date.today():
        raise BookingError("Дата заезда не может быть в прошлом.")
    return start, end


def list_rooms(status: str | None = None, room_type: str | None = None) -> list[dict[str, Any]]:
    query = "SELECT * FROM rooms WHERE 1 = 1"
    params: list[Any] = []
    if status:
        query += " AND lower(status) = lower(?)"
        params.append(status)
    if room_type:
        query += " AND lower(type) = lower(?)"
        params.append(room_type)
    query += " ORDER BY CAST(room_id AS INTEGER)"
    with get_connection() as conn:
        return [dict(row) for row in conn.execute(query, params).fetchall()]


def _overlapping_bookings(
    conn: sqlite3.Connection,
    room_id: str,
    check_in: str,
    check_out: str,
    exclude_booking_id: str | None = None,
) -> list[sqlite3.Row]:
    query = """
        SELECT * FROM bookings
        WHERE room_id = ?
          AND status IN ('confirmed', 'checked_in')
          AND check_in < ?
          AND check_out > ?
    """
    params: list[Any] = [room_id, check_out, check_in]
    if exclude_booking_id:
        query += " AND booking_id != ?"
        params.append(exclude_booking_id)
    return conn.execute(query, params).fetchall()


def find_available_rooms(
    check_in: str,
    check_out: str,
    room_type: str = "",
    guests: int = 1,
    limit: int = 10,
) -> list[dict[str, Any]]:
    start, end = _validate_dates(check_in, check_out)
    query = """
        SELECT r.* FROM rooms r
        WHERE r.status NOT IN ('maintenance', 'out_of_service')
          AND r.capacity >= ?
          AND NOT EXISTS (
              SELECT 1 FROM bookings b
              WHERE b.room_id = r.room_id
                AND b.status IN ('confirmed', 'checked_in')
                AND b.check_in < ?
                AND b.check_out > ?
          )
    """
    params: list[Any] = [guests, end.isoformat(), start.isoformat()]
    if room_type:
        query += " AND lower(r.type) = lower(?)"
        params.append(room_type)
    query += " ORDER BY r.price LIMIT ?"
    params.append(limit)

    with get_connection() as conn:
        rooms = [dict(row) for row in conn.execute(query, params).fetchall()]

    nights = (end - start).days
    for room in rooms:
        room["nights"] = nights
        room["total_price"] = round(room["price"] * nights, 2)
    return rooms


def _next_booking_id(conn: sqlite3.Connection) -> str:
    row = conn.execute(
        """
        SELECT COALESCE(MAX(CAST(SUBSTR(booking_id, 2) AS INTEGER)), 0) AS max_id
        FROM bookings
        WHERE booking_id GLOB 'B[0-9]*'
          AND SUBSTR(booking_id, 2) NOT GLOB '*[^0-9]*'
        """
    ).fetchone()
    return f"B{int(row['max_id']) + 1:03d}"


def _decorate_booking(data: dict[str, Any]) -> dict[str, Any]:
    """Добавляет к брони расчётные поля (ночи, итоговая стоимость)."""
    try:
        nights = (date.fromisoformat(data["check_out"]) - date.fromisoformat(data["check_in"])).days
    except (KeyError, ValueError, TypeError):
        nights = None

    data["nights"] = nights
    data["currency"] = data.get("room_currency") or DEFAULT_CURRENCY
    price = data.get("room_price")
    if nights is not None and price is not None:
        data["total_price"] = round(float(price) * nights, 2)
    return data


def create_booking(
    guest_name: str,
    room_id: str,
    check_in: str,
    check_out: str,
    guests: int = 1,
    guest_email: str = "",
    notes: str = "",
) -> dict[str, Any]:
    guest_name = (guest_name or "").strip()
    if len(guest_name) < 2:
        raise BookingError("Нужно указать имя гостя для бронирования.")

    start, end = _validate_dates(check_in, check_out)
    if guests < 1:
        raise BookingError("Количество гостей должно быть не меньше 1.")

    with get_connection() as conn:
        # Блокировка на запись на всё время проверки и вставки: иначе два
        # параллельных запроса могут получить одинаковый booking_id.
        conn.execute("BEGIN IMMEDIATE")
        room = conn.execute("SELECT * FROM rooms WHERE room_id = ?", (room_id,)).fetchone()
        if room is None:
            raise BookingError(f"Номер {room_id} не найден.")
        if guests > room["capacity"]:
            raise BookingError(
                f"Номер {room_id} вмещает не более {room['capacity']} гостей, запрошено {guests}."
            )
        if room["status"] in BLOCKED_ROOM_STATUSES:
            raise BookingError(f"Номер {room_id} недоступен ({room['status']}).")
        if _overlapping_bookings(conn, room_id, start.isoformat(), end.isoformat()):
            raise BookingError(f"Номер {room_id} уже занят на выбранные даты.")

        booking_id = _next_booking_id(conn)
        now = datetime.now(UTC).isoformat(timespec="seconds")
        conn.execute(
            """
            INSERT INTO bookings (
                booking_id, guest_name, guest_email, room_id, check_in, check_out,
                guests, status, notes, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, 'confirmed', ?, ?, ?)
            """,
            (
                booking_id,
                guest_name,
                guest_email.strip(),
                room_id,
                start.isoformat(),
                end.isoformat(),
                guests,
                notes.strip(),
                now,
                now,
            ),
        )

    booking = get_booking(booking_id)
    assert booking is not None
    logger.info("Создана бронь %s (%s, %s)", booking_id, guest_name, room_id)
    return booking


BOOKING_SELECT = """
    SELECT b.*, r.type AS room_type, r.price AS room_price, r.currency AS room_currency
    FROM bookings b
    LEFT JOIN rooms r ON r.room_id = b.room_id
"""


def get_booking(booking_id: str) -> dict[str, Any] | None:
    with get_connection() as conn:
        row = conn.execute(
            BOOKING_SELECT + " WHERE upper(b.booking_id) = upper(?)", (booking_id.strip(),)
        ).fetchone()
    return _decorate_booking(dict(row)) if row else None


def list_bookings(
    guest_name: str | None = None, status: str | None = None, limit: int = 50
) -> list[dict[str, Any]]:
    query = BOOKING_SELECT + " WHERE 1 = 1"
    params: list[Any] = []
    if guest_name:
        query += " AND lower(b.guest_name) LIKE lower(?)"
        params.append(f"%{guest_name.strip()}%")
    if status:
        query += " AND lower(b.status) = lower(?)"
        params.append(status)
    query += " ORDER BY b.check_in DESC LIMIT ?"
    params.append(limit)
    with get_connection() as conn:
        rows = conn.execute(query, params).fetchall()
    return [_decorate_booking(dict(row)) for row in rows]


def update_booking(
    booking_id: str,
    check_in: str = "",
    check_out: str = "",
    room_id: str = "",
    guests: int = 0,
    notes: str = "",
) -> dict[str, Any]:
    booking = get_booking(booking_id)
    if booking is None:
        raise BookingError(f"Бронь {booking_id} не найдена.")
    if booking["status"] in ("cancelled", "checked_out"):
        raise BookingError(f"Бронь {booking_id} в статусе '{booking['status']}', изменить нельзя.")

    new_in = check_in.strip() or booking["check_in"]
    new_out = check_out.strip() or booking["check_out"]
    new_room = room_id.strip() or booking["room_id"]
    new_guests = guests or booking["guests"]
    new_notes = notes.strip() or booking["notes"]

    start, end = _validate_dates(new_in, new_out)

    with get_connection() as conn:
        conn.execute("BEGIN IMMEDIATE")
        room = conn.execute("SELECT * FROM rooms WHERE room_id = ?", (new_room,)).fetchone()
        if room is None:
            raise BookingError(f"Номер {new_room} не найден.")
        if new_guests > room["capacity"]:
            raise BookingError(f"Номер {new_room} вмещает не более {room['capacity']} гостей.")
        if room["status"] in BLOCKED_ROOM_STATUSES:
            raise BookingError(f"Номер {new_room} недоступен ({room['status']}).")
        if _overlapping_bookings(
            conn,
            new_room,
            start.isoformat(),
            end.isoformat(),
            exclude_booking_id=booking["booking_id"],
        ):
            raise BookingError(f"Номер {new_room} занят на новые даты.")

        conn.execute(
            """
            UPDATE bookings
            SET check_in = ?, check_out = ?, room_id = ?, guests = ?, notes = ?, updated_at = ?
            WHERE booking_id = ?
            """,
            (
                start.isoformat(),
                end.isoformat(),
                new_room,
                new_guests,
                new_notes,
                datetime.now(UTC).isoformat(timespec="seconds"),
                booking["booking_id"],
            ),
        )

    updated = get_booking(booking["booking_id"])
    assert updated is not None
    return updated


def cancel_booking(booking_id: str) -> dict[str, Any]:
    booking = get_booking(booking_id)
    if booking is None:
        raise BookingError(f"Бронь {booking_id} не найдена.")
    if booking["status"] == "cancelled":
        raise BookingError(f"Бронь {booking_id} уже отменена.")
    if booking["status"] == "checked_out":
        raise BookingError(f"Бронь {booking_id} уже завершена, отмена невозможна.")

    with get_connection() as conn:
        conn.execute(
            "UPDATE bookings SET status = 'cancelled', updated_at = ? WHERE booking_id = ?",
            (datetime.now(UTC).isoformat(timespec="seconds"), booking["booking_id"]),
        )
    cancelled = get_booking(booking["booking_id"])
    assert cancelled is not None
    return cancelled


def db_stats() -> dict[str, Any]:
    with get_connection() as conn:
        rooms = conn.execute("SELECT COUNT(*) FROM rooms").fetchone()[0]
        bookings = conn.execute("SELECT COUNT(*) FROM bookings").fetchone()[0]
        active = conn.execute(
            "SELECT COUNT(*) FROM bookings WHERE status IN ('confirmed', 'checked_in')"
        ).fetchone()[0]
    return {"rooms": rooms, "bookings": bookings, "active_bookings": active}
