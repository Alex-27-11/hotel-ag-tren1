from __future__ import annotations

from types import SimpleNamespace

import pytest

from app import rag


def _hit(index: int, source: str, section: str, dense: float | None) -> dict:
    return {
        "text": f"текст {section}",
        "source": source,
        "section": section,
        "chunk_index": index,
        "score": dense if dense is not None else 0.0,
        "dense_score": dense,
        "score_kind": "cosine" if dense is not None else "rrf",
    }


def test_tokenize_stems_parking_forms():
    forms = {"парковка", "парковки", "парковкой", "парковке"}
    stems = {rag._tokenize(word)[0] for word in forms}
    assert len(stems) == 1


def test_bm25_ranks_high_vehicle_section():
    index = rag._BM25Index(rag.load_chunks())
    results = index.search("фургон с боксом на крыше", 10)
    sections = [index.chunks[chunk_index]["section"] for _, chunk_index in results]
    assert any("высоких автомобилей" in section for section in sections)


def test_hybrid_fuses_dense_and_bm25():
    dense_hits = [
        _hit(0, "a.md", "Первый", 0.8),
        _hit(1, "b.md", "Второй", 0.7),
    ]
    chunks = [
        {"text": "текст Первый", "source": "a.md", "section": "Первый", "chunk_index": 0},
        {"text": "текст Третий", "source": "c.md", "section": "Третий", "chunk_index": 2},
    ]
    fake_index = SimpleNamespace(
        chunks=chunks,
        search=lambda query, limit: [(9.0, 1), (5.0, 0)],
    )
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(rag, "_dense_search", lambda query, limit: dense_hits)
    monkeypatch.setattr(rag, "_bm25_index", lambda: fake_index)
    try:
        fused = rag._hybrid_candidates("запрос")
    finally:
        monkeypatch.undo()

    assert len(fused) == 3
    sections = [hit["section"] for hit in fused]
    assert "Третий" in sections
    assert all(0.0 < hit["score"] <= 1.0 for hit in fused)
    assert all(hit["score_kind"] == "rrf" for hit in fused)


class _FakeAnswer:
    def __init__(self, score: float) -> None:
        self.score = score


class _FakeDecisions:
    def __init__(self, scores: list[float]) -> None:
        self.scores = scores
        self.questions: dict | None = None

    def create(self, *, model: str, input: str, questions: dict):
        self.questions = questions
        answers = {f"f{number}": _FakeAnswer(score) for number, score in enumerate(self.scores, 1)}
        return SimpleNamespace(answers=answers)


class _FakeDecisionClient:
    def __init__(self, scores: list[float]) -> None:
        self.decisions = _FakeDecisions(scores)


def test_decision_uses_rubric_and_normalizes(monkeypatch):
    client = _FakeDecisionClient([4.0, 2.0])
    monkeypatch.setattr(rag, "get_decision_client", lambda: client)
    batch = [
        _hit(0, "a.md", "Первый", 0.8),
        _hit(1, "b.md", "Второй", 0.7),
    ]

    probabilities = rag._decision_probs("вопрос", batch)

    assert probabilities == {1: 1.0, 2: 0.5}
    assert client.decisions.questions is not None
    assert client.decisions.questions["f1"]["type"] == "score"
    assert len(client.decisions.questions["f1"]["criteria"]) == len(rag.RERANK_LEVELS)


def test_rerank_sorts_by_decision_score(monkeypatch):
    monkeypatch.setattr(rag, "_decision_probs", lambda query, batch: {1: 0.25, 2: 1.0})
    hits = [
        _hit(0, "a.md", "Первый", 0.8),
        _hit(1, "b.md", "Второй", 0.7),
    ]

    ranked = rag._rerank_hits("вопрос", hits)

    assert ranked is not None
    assert [hit["section"] for hit in ranked] == ["Второй", "Первый"]
    assert ranked[0]["rerank_prob"] == 1.0
    assert 0.0 < ranked[0]["score"] <= 1.0
    assert ranked[0]["score_kind"] == "decision"


def test_normalize_mode_aliases():
    assert rag._normalize_mode("dense") == "dense"
    assert rag._normalize_mode("bm25") == "bm25"
    assert rag._normalize_mode("sparse") == "bm25"
    assert rag._normalize_mode("hybrid") == "hybrid"
    assert rag._normalize_mode("rerank") == "hybrid_rerank"
    assert rag._normalize_mode("hybrid-rerank") == "hybrid_rerank"
    assert rag._normalize_mode("unknown") == "hybrid_rerank"


def test_retrieve_bm25_mode_without_network():
    hits = rag.retrieve("фургон с боксом на крыше", top_k=3, min_score=0, mode="bm25")

    assert hits
    assert hits[0]["score_kind"] == "bm25"
    assert "высоких автомобилей" in hits[0]["section"]


def test_retrieve_filters_by_decision_probability(monkeypatch):
    hit = {
        "text": "текст",
        "source": "a.md",
        "section": "Раздел",
        "chunk_index": 0,
        "score": 0.95,
        "rerank_prob": 0.4,
        "score_kind": "decision",
        "rrf_score": 1 / 60,
    }
    monkeypatch.setattr(rag, "_hybrid_candidates", lambda query: [dict(hit)])
    monkeypatch.setattr(rag, "_rerank_hits", lambda query, hits: [dict(hit)])

    assert rag.retrieve("вопрос", mode="rerank", min_prob=0.5) == []
    assert len(rag.retrieve("вопрос", mode="rerank", min_prob=0.3)) == 1
