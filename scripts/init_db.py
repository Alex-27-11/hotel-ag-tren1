"""Инициализация SQLite: таблицы + моковые данные.

Запуск:
    python -m scripts.init_db
    python -m scripts.init_db --reset   # пересоздать базу
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.db import db_stats, init_db, list_bookings, list_rooms  # noqa: E402


def main() -> int:
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if callable(reconfigure):
        reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="Инициализация SQLite отеля")
    parser.add_argument("--reset", action="store_true", help="удалить и создать базу заново")
    args = parser.parse_args()

    counts = init_db(reset=args.reset)
    print(f"База готова: {counts['rooms']} номеров, {counts['bookings']} броней.")
    print("Статистика:", db_stats())
    print("\nНомера:")
    for room in list_rooms():
        print(
            f"  {room['room_id']:>4}  {room['type']:<9} {room['price']:>7.0f} ₽  "
            f"до {room['capacity']} гостей  статус: {room['status']}"
        )
    print("\nБрони:")
    for booking in list_bookings(limit=10):
        print(
            f"  {booking['booking_id']}  {booking['guest_name']:<16} "
            f"номер {booking['room_id']}  {booking['check_in']} → {booking['check_out']}  "
            f"({booking['status']})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
