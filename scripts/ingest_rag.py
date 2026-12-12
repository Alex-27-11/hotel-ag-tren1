"""Загрузка текстов отеля в Qdrant Cloud (эмбеддинги Gemini Embedding 1).

Запуск:
    python -m scripts.ingest_rag
    python -m scripts.ingest_rag --force    # пересоздать коллекцию
    python -m scripts.ingest_rag --status   # только показать состояние
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.rag import ingest, load_chunks, rag_status  # noqa: E402


def main() -> int:
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if callable(reconfigure):
        reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="Индексация базы знаний отеля в Qdrant")
    parser.add_argument("--force", action="store_true", help="пересоздать коллекцию")
    parser.add_argument("--status", action="store_true", help="только статус коллекции")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpx2").setLevel(logging.WARNING)

    if args.status:
        print(rag_status())
        return 0

    chunks = load_chunks()
    print(f"Подготовлено чанков: {len(chunks)}")
    for source in sorted({chunk["source"] for chunk in chunks}):
        count = sum(1 for chunk in chunks if chunk["source"] == source)
        print(f"  {source}: {count}")

    result = ingest(force=args.force)
    print("\nРезультат:", result)
    print("Статус коллекции:", rag_status())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
