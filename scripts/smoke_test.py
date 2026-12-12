"""Сквозной smoke-тест API и маршрутизации агентов.

Перед запуском поднимите сервер:
    uvicorn main:app --port 8000

Затем:
    python -m scripts.smoke_test
    python -m scripts.smoke_test --base-url http://127.0.0.1:8000 --skip-chat
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from datetime import date, timedelta
from typing import Any

import requests

_reconfigure = getattr(sys.stdout, "reconfigure", None)
if callable(_reconfigure):
    _reconfigure(encoding="utf-8", errors="replace")

PASSED: list[str] = []
FAILED: list[str] = []
SKIPPED: list[str] = []


class QuotaExceeded(RuntimeError):
    """Gemini вернул 429: лимит бесплатного тарифа, сценарий пропускается."""


def check(name: str, condition: bool, detail: Any = "") -> None:
    if condition:
        PASSED.append(name)
        print(f"[ OK ] {name}")
    else:
        FAILED.append(name)
        print(f"[FAIL] {name} — {detail}")


def get(base: str, path: str) -> requests.Response:
    return requests.get(f"{base}{path}", timeout=30)


def post(base: str, path: str, payload: dict) -> requests.Response:
    return requests.post(f"{base}{path}", json=payload, timeout=180)


def chat(base: str, message: str, thread_id: str) -> dict:
    response = post(base, "/api/chat", {"message": message, "thread_id": thread_id})
    if response.status_code == 429:
        detail = response.json().get("detail", "429 RESOURCE_EXHAUSTED")
        raise QuotaExceeded(detail)
    if response.status_code != 200:
        raise RuntimeError(f"HTTP {response.status_code}: {response.text[:300]}")
    return response.json()


def main() -> int:
    parser = argparse.ArgumentParser(description="Smoke-тест мультиагентного помощника отеля")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument(
        "--skip-chat", action="store_true", help="не вызывать LLM (быстрая проверка)"
    )
    parser.add_argument("--wait", type=int, default=0, help="ждать сервер N секунд")
    parser.add_argument(
        "--pause",
        type=int,
        default=0,
        help="пауза между сценариями, сек (для free tier Gemini поставьте 60–70)",
    )
    args = parser.parse_args()
    base = args.base_url.rstrip("/")

    for _ in range(args.wait):
        try:
            if get(base, "/api/health").status_code == 200:
                break
        except requests.RequestException:
            time.sleep(1)

    print(f"\n=== Health: {base}/api/health ===")
    try:
        health = get(base, "/api/health").json()
    except requests.RequestException as exc:
        print(f"Сервер недоступен: {exc}")
        print("Запустите: uvicorn main:app --reload --port 8000")
        return 1

    print(f"  супервизор: {health.get('models', {}).get('supervisor')}")
    print(f"  подагенты:  {health.get('models', {}).get('subagent')}")
    print(f"  эмбеддинги: {health.get('models', {}).get('embedding')}")
    print(f"  граф готов: {health.get('graph_ready')}  (ошибка: {health.get('graph_error')})")
    print(f"  SQLite:     {health.get('database')}")
    print(f"  Qdrant:     {health.get('rag')}")

    check("health отвечает", health.get("status") == "ok", health)
    check("граф собран", bool(health.get("graph_ready")), health.get("graph_error"))
    check("Qdrant готов", bool(health.get("rag", {}).get("ready")), health.get("rag"))

    rooms = get(base, "/api/rooms").json()
    check("номера загружены", isinstance(rooms, list) and len(rooms) >= 5, len(rooms))
    check(
        "есть разные типы номеров",
        len({room["type"] for room in rooms}) >= 3,
        {room["type"] for room in rooms},
    )

    bookings = get(base, "/api/bookings").json()
    check("брони загружены", isinstance(bookings, list) and len(bookings) >= 3, len(bookings))

    if args.skip_chat:
        print("\nLLM-сценарии пропущены (--skip-chat).")
        return summarize()

    stamp = int(time.time())
    guest = f"Смоук Тест {stamp}"
    check_in = (date.today() + timedelta(days=40)).isoformat()
    check_out = (date.today() + timedelta(days=43)).isoformat()

    print("\n=== Сценарий 1: бронирование ===")
    try:
        result = chat(
            base,
            f"Забронируйте номер Deluxe с {check_in} по {check_out} на имя {guest}, "
            f"1 гость, email smoke@example.com",
            f"smoke-booking-{stamp}",
        )
        print(f"  агенты: {result['agents_used']}")
        print(f"  ответ:  {result['reply'][:400]}")
        check(
            "бронь: выбран booking_agent",
            "booking_agent" in result["agents_used"],
            result["agents_used"],
        )
        match = re.search(r"\bB\d{3,}\b", result["reply"])
        check("бронь: номер брони в ответе", bool(match), result["reply"][:200])
        if match:
            booking = get(base, f"/api/bookings/{match.group(0)}").json()
            check("бронь: сохранена в SQLite", booking.get("guest_name") == guest, booking)
            check(
                "бронь: даты совпадают",
                booking.get("check_in") == check_in,
                booking.get("check_in"),
            )
            print("\n=== Сценарий 2: отмена брони ===")
            if args.pause:
                print(f"  пауза {args.pause} с (лимит Gemini)…")
                time.sleep(args.pause)
            cancelled = chat(base, f"Отмените бронь {match.group(0)}", f"smoke-cancel-{stamp}")
            print(f"  агенты: {cancelled['agents_used']}")
            print(f"  ответ:  {cancelled['reply'][:300]}")
            after = get(base, f"/api/bookings/{match.group(0)}").json()
            check(
                "отмена: статус cancelled",
                after.get("status") == "cancelled",
                after.get("status"),
            )
    except QuotaExceeded as exc:
        SKIPPED.append("бронирование")
        print(f"[SKIP] квота Gemini: {str(exc)[:160]}")
    except Exception as exc:  # noqa: BLE001
        check("сценарий бронирования", False, exc)

    print("\n=== Сценарий 3: вопрос об отеле (RAG) ===")
    if args.pause:
        time.sleep(args.pause)
    try:
        result = chat(
            base,
            "Во сколько заезд и до скольки работает бассейн?",
            f"smoke-info-{stamp}",
        )
        print(f"  агенты: {result['agents_used']}")
        print(f"  ответ:  {result['reply'][:400]}")
        check(
            "инфо: выбран info_agent",
            "info_agent" in result["agents_used"],
            result["agents_used"],
        )
        check("инфо: ответ не пустой", len(result["reply"]) > 20, result["reply"][:100])
    except QuotaExceeded as exc:
        SKIPPED.append("информация")
        print(f"[SKIP] квота Gemini: {str(exc)[:160]}")
    except Exception as exc:  # noqa: BLE001
        check("сценарий информации", False, exc)

    print("\n=== Сценарий 4: консьерж ===")
    if args.pause:
        time.sleep(args.pause)
    try:
        result = chat(
            base,
            "Посоветуйте ресторан рядом, любим морепродукты",
            f"smoke-concierge-{stamp}",
        )
        print(f"  агенты: {result['agents_used']}")
        print(f"  ответ:  {result['reply'][:400]}")
        check(
            "консьерж: выбран concierge_agent",
            "concierge_agent" in result["agents_used"],
            result["agents_used"],
        )
    except QuotaExceeded as exc:
        SKIPPED.append("консьерж")
        print(f"[SKIP] квота Gemini: {str(exc)[:160]}")
    except Exception as exc:  # noqa: BLE001
        check("сценарий консьержа", False, exc)

    return summarize()


def summarize() -> int:
    print("\n" + "=" * 60)
    print(f"Пройдено: {len(PASSED)}   Провалено: {len(FAILED)}   Пропущено: {len(SKIPPED)}")
    if SKIPPED:
        print("Пропущены из-за лимита Gemini (429): " + ", ".join(SKIPPED))
        print("Повторите через минуту или включите биллинг для ключа.")
    if FAILED:
        for name in FAILED:
            print(f"  ✗ {name}")
        return 1
    if SKIPPED:
        print("Часть сценариев не запускалась — это не «зелёный» прогон (код 2).")
        return 2
    print("Все проверки пройдены ✅")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
