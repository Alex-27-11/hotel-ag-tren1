"""Оценка качества поиска по базе знаний отеля.

Скрипт прогоняет набор вопросов с эталонными фрагментами и считает:

* ``recall@N`` — попал ли правильный фрагмент в пул кандидатов (потолок поиска);
* ``hit@K``   — попал ли правильный фрагмент в те K фрагментов, что уходят в LLM;
* ``MRR@K``   — насколько высоко стоит первый правильный фрагмент;
* негативные кейсы — не выдаёт ли поиск ответ там, где его нет.

Поддерживает ablation: один и тот же набор вопросов прогоняется в режимах
``dense`` (только косинус), ``hybrid`` (BM25 + RRF) и ``rerank``
(гибрид + Gemini Decision 1). Multi-hop кейсы задаются через ``expect_all``:
каждая группа должна быть покрыта хотя бы одним фрагментом.

Запуск (перед этим поднимите индекс: ``python -m scripts.ingest_rag``):

    python -m scripts.eval_retrieval
    python -m scripts.eval_retrieval --modes dense hybrid rerank
    python -m scripts.eval_retrieval --modes rerank --top-k 4 --candidates 20
    python -m scripts.eval_retrieval --limit 10 --pause 2
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import get_settings  # noqa: E402
from app.rag import RagNotReady, retrieve  # noqa: E402

DEFAULT_CASES = ROOT / "data" / "eval" / "retrieval_cases.json"
MODE_ALIASES = {
    "dense": "dense",
    "bm25": "bm25",
    "hybrid": "hybrid",
    "rerank": "hybrid_rerank",
}


def load_cases(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    cases = data["cases"] if isinstance(data, dict) else data
    for case in cases:
        if "query" not in case:
            raise ValueError(f"Некорректный кейс: {case!r}")
        if not case.get("expect") and not case.get("expect_all") and "expect" not in case:
            raise ValueError(f"У кейса нет expect/expect_all: {case!r}")
    return cases


def section_matches(hit_section: str, expected_section: str) -> bool:
    """Секция совпала точно или является подразделом ожидаемой («X — Y»)."""
    return hit_section == expected_section or hit_section.startswith(f"{expected_section} — ")


def matches(hit: dict[str, Any], expected: dict[str, str]) -> bool:
    return hit.get("source") == expected.get("source") and section_matches(
        str(hit.get("section", "")), str(expected.get("section", ""))
    )


def first_rank(hits: list[dict[str, Any]], expected: list[dict[str, str]]) -> int | None:
    for rank, hit in enumerate(hits, start=1):
        if any(matches(hit, gold) for gold in expected):
            return rank
    return None


def covered_rank(hits: list[dict[str, Any]], case: dict[str, Any]) -> int | None:
    """Для multi-hop возвращает ранг, на котором покрыта последняя группа."""
    if case.get("expect_all"):
        ranks: list[int] = []
        for group in case["expect_all"]:
            rank = first_rank(hits, group)
            if rank is None:
                return None
            ranks.append(rank)
        return max(ranks)
    return first_rank(hits, case.get("expect") or [])


def is_quota_error(exc: Exception) -> bool:
    text = str(exc).lower()
    return "429" in text or "quota" in text or "resource_exhausted" in text


def evaluate(
    mode: str,
    positives: list[dict[str, Any]],
    negatives: list[dict[str, Any]],
    args: argparse.Namespace,
    settings: Any,
    verbose: bool,
) -> dict[str, Any]:
    hits_at_k = 0
    hits_at_n = 0
    reciprocal_ranks: list[float] = []
    misses: list[tuple[str, list[dict[str, Any]]]] = []
    false_positives: list[tuple[str, list[dict[str, Any]]]] = []
    details: list[dict[str, Any]] = []
    skipped = 0

    if verbose:
        print(f"\n=== режим {mode} ===")

    for index, case in enumerate(positives, start=1):
        if args.pause and index > 1:
            time.sleep(args.pause)
        query = case["query"]
        try:
            candidates = retrieve(
                query,
                top_k=args.candidates,
                min_score=0,
                min_prob=0,
                mode=mode,
            )
        except RagNotReady as exc:
            print(f"Индекс не готов: {exc}")
            raise SystemExit(2) from exc
        except Exception as exc:  # noqa: BLE001 - внешний сервис
            if is_quota_error(exc):
                skipped += 1
                print(f"[SKIP] {query[:70]} — квота Gemini")
                continue
            raise

        rank = covered_rank(candidates, case)
        details.append(
            {
                "query": query,
                "rank": rank,
                "top": [
                    {
                        "source": hit["source"],
                        "section": hit["section"],
                        "score": hit["score"],
                    }
                    for hit in candidates[: args.top_k]
                ],
            }
        )
        if rank is not None:
            hits_at_n += 1
            reciprocal_ranks.append(1 / rank)
            if rank <= args.top_k:
                hits_at_k += 1
                mark = "OK  "
            else:
                mark = "RANK"
        else:
            mark = "MISS"
            reciprocal_ranks.append(0.0)
            misses.append((query, candidates))

        if verbose:
            top = ", ".join(
                f"{hit['source']}:{hit['section']} ({hit['score']})"
                for hit in candidates[: args.top_k]
            )
            rank_label = f"#{rank}" if rank else "—"
            print(f"[{mark}] {query[:64]:<66} ранг={rank_label:<3} топ: {top or '—'}")

    for query, candidates in misses:
        if verbose:
            print(f"\n  MISS: {query}")
            for hit in candidates[: args.candidates]:
                print(f"        {hit['score']:>6}  {hit['source']} / {hit['section']}")

    for index, case in enumerate(negatives, start=1):
        if args.pause and index > 1:
            time.sleep(args.pause)
        query = case["query"]
        try:
            # Негативные кейсы проверяем с рабочим порогом: ответа быть не должно.
            found = retrieve(
                query,
                top_k=args.top_k,
                min_score=args.min_score,
                min_prob=args.min_prob,
                mode=mode,
            )
        except Exception as exc:  # noqa: BLE001 - внешний сервис
            if is_quota_error(exc):
                skipped += 1
                print(f"[SKIP] {query[:70]} — квота Gemini")
                continue
            raise
        if found:
            false_positives.append((query, found))
            if verbose:
                print(
                    f"[FP  ] {query[:64]:<66} найдено: {found[0]['source']} / {found[0]['section']}"
                )
        elif verbose:
            print(f"[OK  ] {query[:64]:<66} корректно пусто")

    total = len(positives) - skipped
    hit_k = hits_at_k / total if total else 0.0
    hit_n = hits_at_n / total if total else 0.0
    mrr = sum(reciprocal_ranks) / len(reciprocal_ranks) if reciprocal_ranks else 0.0

    if verbose:
        print("\n" + "-" * 72)
        print(f"Кейсов с ответом:        {total} (пропущено из-за квоты: {skipped})")
        print(
            f"recall@{args.candidates}:{'':<14} {hits_at_n}/{total} ({hit_n:.0%})"
            "  ← потолок первого этапа"
        )
        print(f"hit@{args.top_k}:{'':<19} {hits_at_k}/{total} ({hit_k:.0%})")
        print(f"MRR@{args.top_k}:{'':<19} {mrr:.2f}")
        print(f"Негативных кейсов:       {len(negatives)} (ложных ответов: {len(false_positives)})")

    if verbose and false_positives:
        print("\nЛожные срабатывания на вопрос без ответа:")
        for query, found in false_positives:
            print(f"  - {query} → {found[0]['source']} / {found[0]['section']}")

    return {
        "mode": mode,
        "positive_cases": len(positives),
        "evaluated": total,
        "skipped": skipped,
        "recall_at_candidates": round(hit_n, 4),
        "hit_at_k": round(hit_k, 4),
        "mrr": round(mrr, 4),
        "negative_cases": len(negatives),
        "false_positives": len(false_positives),
        "false_positive_queries": [query for query, _ in false_positives],
        "misses": [query for query, _ in misses],
        "details": details,
        "settings": {
            "top_k": args.top_k,
            "candidates": args.candidates,
            "rag_min_score": settings.rag_min_score,
            "rerank_min_prob": settings.rerank_min_prob,
            "rerank_model": settings.rerank_model,
        },
    }


def print_table(results: list[dict[str, Any]]) -> None:
    print("\n" + "=" * 72)
    print(f"{'режим':<10}{'recall@N':>12}{'hit@K':>10}{'MRR':>8}{'FP':>6}")
    print("-" * 72)
    for result in results:
        print(
            f"{result['mode']:<10}"
            f"{result['recall_at_candidates']:>11.0%}"
            f"{result['hit_at_k']:>10.0%}"
            f"{result['mrr']:>8.2f}"
            f"{result['false_positives']:>6}"
        )
    print("=" * 72)


def main() -> int:
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if callable(reconfigure):
        reconfigure(encoding="utf-8", errors="replace")

    settings = get_settings()
    parser = argparse.ArgumentParser(description="Оценка retrieval по базе знаний отеля")
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES, help="JSON с кейсами")
    parser.add_argument(
        "--modes",
        nargs="+",
        default=["dense", "hybrid", "rerank"],
        choices=sorted(MODE_ALIASES),
        help="режимы для ablation (по умолчанию все три)",
    )
    parser.add_argument(
        "--candidates",
        type=int,
        default=20,
        help="сколько кандидатов запрашивать у поиска",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=settings.rag_top_k,
        help="сколько фрагментов реально уходит в LLM (hit@K)",
    )
    parser.add_argument("--limit", type=int, default=0, help="проверить только N кейсов")
    parser.add_argument("--pause", type=float, default=0.0, help="пауза между вопросами, сек")
    parser.add_argument(
        "--min-score",
        type=float,
        default=None,
        help="переопределить RAG_MIN_SCORE для негативных кейсов",
    )
    parser.add_argument(
        "--min-prob",
        type=float,
        default=None,
        help="переопределить RERANK_MIN_PROB для негативных кейсов",
    )
    parser.add_argument(
        "--fail-under",
        type=float,
        default=None,
        help="вернуть код 1, если hit@K лучшего режима ниже этого значения (например, 0.85)",
    )
    parser.add_argument(
        "--fail-mode",
        choices=sorted(MODE_ALIASES),
        default="rerank",
        help="режим, по которому проверяется --fail-under",
    )
    parser.add_argument("--json-out", type=Path, default=None, help="сохранить метрики в JSON")
    parser.add_argument("--verbose", action="store_true", help="печатать каждый кейс")
    args = parser.parse_args()

    cases = load_cases(args.cases)
    if args.limit:
        cases = cases[: args.limit]

    positives = [case for case in cases if case.get("expect") or case.get("expect_all")]
    negatives = [case for case in cases if not case.get("expect") and not case.get("expect_all")]

    verbose = args.verbose or len(args.modes) == 1
    results: list[dict[str, Any]] = []
    for mode in args.modes:
        results.append(evaluate(mode, positives, negatives, args, settings, verbose))

    if len(results) == 1:
        if args.verbose:
            pass
    else:
        print_table(results)

    if args.json_out:
        payload = {
            "version": 2,
            "cases_file": str(args.cases),
            "results": results,
        }
        args.json_out.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(f"\nМетрики сохранены: {args.json_out}")

    if args.fail_under is not None:
        matched = next((result for result in results if result["mode"] == args.fail_mode), None)
        if matched is None:
            print(f"\nFAIL: режим {args.fail_mode} не запускался")
            return 1
        if matched["hit_at_k"] < args.fail_under:
            print(
                f"\nFAIL: hit@{args.top_k}={matched['hit_at_k']:.0%} "
                f"ниже порога {args.fail_under:.0%}"
            )
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
