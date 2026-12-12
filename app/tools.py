"""Инструменты (Tools) для агентов.

Каждый инструмент возвращает строку JSON: LLM проще соблюдать формат, а ошибки
бизнес-логики не роняют граф, а объясняются гостю.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from langchain_core.tools import tool

from app import db
from app.config import get_settings
from app.rag import RagNotReady, format_hits, retrieve

logger = logging.getLogger(__name__)


def _ok(data: Any) -> str:
    return json.dumps({"ok": True, "data": data}, ensure_ascii=False, indent=2, default=str)


def _error(message: str) -> str:
    return json.dumps({"ok": False, "error": message}, ensure_ascii=False)


# ---------------------------------------------------------------------------
# Booking Agent
# ---------------------------------------------------------------------------
@tool
def check_room_availability(check_in: str, check_out: str, room_type: str, guests: int) -> str:
    """Проверить свободные номера на даты заезда и выезда.

    Args:
        check_in: дата заезда в формате YYYY-MM-DD.
        check_out: дата выезда в формате YYYY-MM-DD (позже check_in).
        room_type: тип номера: Standard, Deluxe, Family, Suite. Пустая строка — любой тип.
        guests: количество гостей (целое число, минимум 1).
    """
    try:
        rooms = db.find_available_rooms(
            check_in=check_in,
            check_out=check_out,
            room_type=room_type.strip(),
            guests=max(int(guests), 1),
        )
    except db.BookingError as exc:
        return _error(str(exc))
    if not rooms:
        return _ok(
            {
                "available": False,
                "message": (
                    "Свободных номеров на эти даты нет. Предложите другие даты или тип номера."
                ),
            }
        )
    return _ok({"available": True, "check_in": check_in, "check_out": check_out, "rooms": rooms})


@tool
def create_booking(
    guest_name: str,
    room_id: str,
    check_in: str,
    check_out: str,
    guests: int,
    guest_email: str,
    notes: str,
) -> str:
    """Создать бронирование номера.

    Args:
        guest_name: имя гостя.
        room_id: идентификатор номера, например "201" (сначала проверьте доступность).
        check_in: дата заезда YYYY-MM-DD.
        check_out: дата выезда YYYY-MM-DD.
        guests: количество гостей.
        guest_email: email гостя; пустая строка, если гость не указал.
        notes: пожелания гостя; пустая строка, если нет.
    """
    try:
        booking = db.create_booking(
            guest_name=guest_name,
            room_id=room_id.strip(),
            check_in=check_in,
            check_out=check_out,
            guests=max(int(guests), 1),
            guest_email=guest_email,
            notes=notes,
        )
    except db.BookingError as exc:
        return _error(str(exc))
    return _ok(
        {
            "booking": booking,
            "message": (
                f"Бронь {booking['booking_id']} создана. Сообщите гостю номер брони, "
                f"даты и итоговую стоимость."
            ),
        }
    )


@tool
def get_booking(booking_id: str) -> str:
    """Найти бронирование по номеру брони (например, B001).

    Args:
        booking_id: номер брони, выданный при создании.
    """
    booking = db.get_booking(booking_id)
    if booking is None:
        return _error(f"Бронь {booking_id} не найдена. Уточните номер брони у гостя.")
    return _ok(booking)


@tool
def find_guest_bookings(guest_name: str) -> str:
    """Найти все бронирования гостя по имени.

    Args:
        guest_name: имя гостя или его часть.
    """
    bookings = db.list_bookings(guest_name=guest_name)
    if not bookings:
        return _ok({"bookings": [], "message": "Брони на это имя не найдены."})
    return _ok({"bookings": bookings})


@tool
def modify_booking(
    booking_id: str,
    check_in: str,
    check_out: str,
    room_id: str,
    guests: int,
) -> str:
    """Изменить даты, номер или количество гостей в существующей брони.

    Незаданные параметры передавайте пустой строкой (или 0 для guests) — они не изменятся.

    Args:
        booking_id: номер брони.
        check_in: новая дата заезда YYYY-MM-DD или пустая строка.
        check_out: новая дата выезда YYYY-MM-DD или пустая строка.
        room_id: новый номер или пустая строка.
        guests: новое количество гостей или 0.
    """
    try:
        booking = db.update_booking(
            booking_id=booking_id,
            check_in=check_in,
            check_out=check_out,
            room_id=room_id,
            guests=int(guests or 0),
        )
    except db.BookingError as exc:
        return _error(str(exc))
    return _ok({"booking": booking, "message": f"Бронь {booking['booking_id']} обновлена."})


@tool
def cancel_booking(booking_id: str) -> str:
    """Отменить бронирование.

    Args:
        booking_id: номер брони.
    """
    try:
        booking = db.cancel_booking(booking_id)
    except db.BookingError as exc:
        return _error(str(exc))
    return _ok({"booking": booking, "message": f"Бронь {booking['booking_id']} отменена."})


# ---------------------------------------------------------------------------
# Info Agent (RAG)
# ---------------------------------------------------------------------------
@tool
def retrieve_hotel_info(query: str) -> str:
    """Найти информацию об отеле в базе знаний: правила, заезд/выезд, отмена, удобства,
    два бассейна, спа, Wi-Fi, парковка и электромобили, завтрак, рестораны, номера, дети,
    животные, мероприятия, доступная среда, безопасность, сезонность, лояльность, FAQ.

    Args:
        query: вопрос гостя или ключевые слова для поиска (на русском или английском).
    """
    try:
        hits = retrieve(query, top_k=get_settings().rag_top_k)
    except RagNotReady as exc:
        return _error(str(exc))
    except Exception as exc:  # noqa: BLE001 - Qdrant/Gemini могут быть недоступны
        logger.exception("Ошибка поиска в Qdrant")
        return _error(f"Не удалось выполнить поиск по базе знаний: {exc}")
    return _ok(
        {
            "query": query,
            "results": hits,
            "formatted": format_hits(hits),
            "instruction": "Отвечай только на основе найденных фрагментов, ссылайся на источник.",
        }
    )


# ---------------------------------------------------------------------------
# Concierge Agent
# ---------------------------------------------------------------------------
@tool
def recommend_places(category: str) -> str:
    """Подобрать рекомендации рядом с отелем.

    Args:
        category: одно из значений: restaurants, tours, transport, family, all.
    """
    settings = get_settings()
    try:
        data = json.loads(settings.recommendations_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return _error(f"Файл рекомендаций не найден: {settings.recommendations_path}")
    except json.JSONDecodeError as exc:
        return _error(f"Файл рекомендаций повреждён: {exc}")

    key = category.strip().lower()
    if key in ("", "all", "все"):
        return _ok(data)
    if key not in data:
        return _error(
            "Неизвестная категория. Доступны: restaurants, tours, transport, family, all."
        )
    return _ok({key: data[key]})


BOOKING_TOOLS = [
    check_room_availability,
    create_booking,
    get_booking,
    find_guest_bookings,
    modify_booking,
    cancel_booking,
]

INFO_TOOLS = [retrieve_hotel_info]

CONCIERGE_TOOLS = [recommend_places]
