from __future__ import annotations

from types import SimpleNamespace

import pytest

from app import rag
from app.config import get_settings


@pytest.fixture(autouse=True)
def _qdrant_env(monkeypatch):
    """Без реальных ключей: всё общение с Qdrant и Gemini замокано."""
    monkeypatch.setenv("QDRANT_URL", "https://example.qdrant.io")
    monkeypatch.setenv("QDRANT_API_KEY", "test-key")
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


class FakeCollectionInfo:
    def __init__(self, size: int = 3072, metadata: dict | None = None):
        self.config = SimpleNamespace(
            params=SimpleNamespace(vectors=SimpleNamespace(size=size)),
            metadata=metadata,
        )


class FakeQdrant:
    def __init__(
        self,
        exists: bool = True,
        count: int = 39,
        size: int = 3072,
        metadata: dict | None = None,
    ):
        self.exists = exists
        self.points_count = count
        self.info = FakeCollectionInfo(size, metadata)
        self.deleted = False
        self.created_metadata: dict | None = None
        self.upserted = 0

    def collection_exists(self, name: str) -> bool:
        return self.exists

    def count(self, name: str, exact: bool = True) -> SimpleNamespace:
        return SimpleNamespace(count=self.points_count)

    def get_collection(self, name: str) -> FakeCollectionInfo:
        return self.info

    def delete_collection(self, name: str) -> None:
        self.deleted = True
        self.exists = False

    def create_collection(self, collection_name, vectors_config, metadata=None) -> None:
        self.created_metadata = metadata
        self.exists = True

    def upsert(self, collection_name, points, wait=True) -> None:
        self.upserted += len(points)


def _fake_embed(texts, task_type="retrieval_document"):
    return [[1.0, 0.0, 0.0] for _ in texts]


def test_fingerprint_is_stable_and_sensitive():
    chunks = [
        {"source": "a.md", "section": "Раздел", "text": "текст", "chunk_index": 0},
    ]
    assert rag.chunks_fingerprint(chunks) == rag.chunks_fingerprint(list(chunks))

    changed = [dict(chunks[0], text="текст изменён")]
    assert rag.chunks_fingerprint(chunks) != rag.chunks_fingerprint(changed)


def test_ingest_skips_when_fingerprint_matches(monkeypatch):
    client = FakeQdrant(
        metadata={
            "fingerprint": rag.chunks_fingerprint(),
            "embedding_model": get_settings().embedding_model,
        }
    )
    monkeypatch.setattr(rag, "get_client", lambda: client)
    monkeypatch.setattr(rag, "_embed", _fake_embed)

    result = rag.ingest(force=False)

    assert result["status"] == "skipped"
    assert result["reason"] == "тексты не изменились"
    assert client.upserted == 0
    assert client.deleted is False


def test_ingest_reindexes_when_texts_changed(monkeypatch):
    client = FakeQdrant(
        metadata={
            "fingerprint": "stale-fingerprint",
            "embedding_model": get_settings().embedding_model,
        }
    )
    monkeypatch.setattr(rag, "get_client", lambda: client)
    monkeypatch.setattr(rag, "_embed", _fake_embed)

    result = rag.ingest(force=False)

    assert result["status"] == "indexed"
    assert client.deleted is True
    assert client.upserted == len(rag.load_chunks())
    assert client.created_metadata["fingerprint"] == rag.chunks_fingerprint()


def test_ingest_reindexes_legacy_collection_without_fingerprint(monkeypatch):
    """Коллекция старой версии: отпечатка нет, значит индекс неизвестной свежести."""
    client = FakeQdrant(metadata=None)
    monkeypatch.setattr(rag, "get_client", lambda: client)
    monkeypatch.setattr(rag, "_embed", _fake_embed)

    result = rag.ingest(force=False)

    assert result["status"] == "indexed"
    assert client.created_metadata["fingerprint"] == rag.chunks_fingerprint()


def test_ingest_reindexes_on_embedding_model_change(monkeypatch):
    client = FakeQdrant(
        metadata={
            "fingerprint": rag.chunks_fingerprint(),
            "embedding_model": "some-old-embedding-model",
        }
    )
    monkeypatch.setattr(rag, "get_client", lambda: client)
    monkeypatch.setattr(rag, "_embed", _fake_embed)

    assert rag.ingest(force=False)["status"] == "indexed"


class FakeQueryClient:
    def __init__(self, points: list[SimpleNamespace]):
        self._points = points

    def collection_exists(self, name: str) -> bool:
        return True

    def query_points(self, **kwargs) -> SimpleNamespace:
        return SimpleNamespace(points=self._points)


def _point(score: float, text: str) -> SimpleNamespace:
    return SimpleNamespace(
        score=score,
        payload={"text": text, "source": "01_policies.md", "section": "Заезд"},
    )


def _patch_query(monkeypatch, scores: list[float]) -> None:
    points = [_point(score, f"фрагмент {index}") for index, score in enumerate(scores)]
    monkeypatch.setattr(rag, "get_client", lambda: FakeQueryClient(points))
    monkeypatch.setattr(rag, "_embed", lambda texts, task_type=None: [[1.0, 0.0]])
    rag._embed_query.cache_clear()
    monkeypatch.setattr(rag, "_embed_query", lambda text: [1.0, 0.0])


def test_retrieve_drops_hits_below_threshold(monkeypatch):
    _patch_query(monkeypatch, [0.91, 0.74, 0.55, 0.31])

    hits = rag.retrieve("во сколько заезд", min_score=0.5, mode="dense")

    assert [hit["score"] for hit in hits] == [0.91, 0.74, 0.55]


def test_retrieve_returns_empty_when_everything_is_noise(monkeypatch):
    _patch_query(monkeypatch, [0.4, 0.32, 0.2])

    assert rag.retrieve("как оформить визу в Японию", mode="dense") == []


def test_retrieve_threshold_can_be_disabled(monkeypatch):
    _patch_query(monkeypatch, [0.4, 0.1])

    assert len(rag.retrieve("что угодно", min_score=0, mode="dense")) == 2
