"""Оценка качества маршрутизации супервизора.

Прогоняет набор сообщений гостя и проверяет, что запрос ушёл профильному агенту.
Перед запуском поднимите сервер:

    uvicorn main:app --port 8000
    python -m scripts.eval_routing --pause 60
"""

from __future__ import annotations

import argparse
import sys
import time

import requests

SCENARIOS: list[tuple[str, str]] = [
    ("Во сколько заезд и до скольки работает бассейн?", "info_agent"),
    ("Можно ли приехать с собакой?", "info_agent"),
    ("Есть ли парковка и сколько стоит?", "info_agent"),
    ("Какой пароль от Wi-Fi?", "info_agent"),
    ("Можно ли отменить бронь бесплатно?", "info_agent"),
    ("Есть ли свободные Deluxe на 20-23 декабря?", "booking_agent"),
    ("Забронируйте Family на 10-13 января, 4 гостя, Анна Смирнова", "booking_agent"),
    ("Отмените мою бронь B003", "booking_agent"),
    ("Измените даты брони B001 на 18-20 ноября", "booking_agent"),
    ("Посоветуйте ресторан с морепродуктами рядом", "concierge_agent"),
    ("Куда сходить с детьми?", "concierge_agent"),
    ("Какие экскурсии вы предлагаете?", "concierge_agent"),
    ("Как добраться из аэропорта?", "concierge_agent"),
]


def main() -> int:
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if callable(reconfigure):
        reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="Оценка маршрутизации агентов")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--pause", type=int, default=0, help="пауза между запросами, сек")
    parser.add_argument("--limit", type=int, default=0, help="проверить только N сценариев")
    args = parser.parse_args()

    scenarios = SCENARIOS[: args.limit or None]
    base = args.base_url.rstrip("/")

    passed = 0
    skipped = 0
    for index, (message, expected) in enumerate(scenarios, start=1):
        if args.pause and index > 1:
            time.sleep(args.pause)
        try:
            response = requests.post(
                f"{base}/api/chat",
                json={"message": message, "thread_id": f"eval-{index}"},
                timeout=180,
            )
        except requests.RequestException as exc:
            print(f"[ERR ] {message[:60]}: {exc}")
            continue

        if response.status_code == 429:
            skipped += 1
            print(f"[SKIP] {message[:60]} — квота Gemini")
            continue
        if response.status_code != 200:
            print(f"[ERR ] {message[:60]} — HTTP {response.status_code}")
            continue

        used = response.json().get("agents_used", [])
        ok = expected in used
        passed += int(ok)
        mark = "OK  " if ok else "FAIL"
        print(f"[{mark}] {message[:60]:<62} → {', '.join(used) or '—'} (ожидался {expected})")

    total = len(scenarios) - skipped
    accuracy = (passed / total * 100) if total else 0.0
    print(f"\nТочность маршрутизации: {passed}/{total} ({accuracy:.0f}%), пропущено: {skipped}")
    return 0 if total and passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
