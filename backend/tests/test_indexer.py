"""Indexing tests.

Fast tests use a fake embedder (no model download) to check the bookkeeping.
`models` tests use the real FastEmbed models + in-memory Qdrant to check search quality basics.
"""

import hashlib
from pathlib import Path

import pytest
from qdrant_client import QdrantClient, models

from app.config import Settings
from app.ingest.chunker import Chunk
from app.retrieval.embeddings import Sparse
from app.retrieval.indexer import index_chunks, point_id
from app.retrieval.qdrant_store import DENSE_VECTOR, SPARSE_VECTOR

PDF = Path(__file__).resolve().parents[1] / "data/raw/laws_of_the_game_2026_27_en.pdf"


class FakeEmbedder:
    """Deterministic 8-dim vectors from a hash; sparse = one id per distinct word."""

    dense_size = 8

    def _dense(self, text: str) -> list[float]:
        h = hashlib.sha256(text.encode()).digest()
        return [b / 255 + 0.01 for b in h[:8]]

    def _sparse(self, text: str) -> Sparse:
        ids = sorted({int(hashlib.md5(w.encode()).hexdigest()[:6], 16) for w in text.split()})
        return Sparse(ids, [1.0] * len(ids))

    def embed_documents(self, texts):
        return [self._dense(t) for t in texts], [self._sparse(t) for t in texts]

    def embed_query(self, text):
        return self._dense(text), self._sparse(text)


def make_chunk(i: int, law: int = 1, text: str | None = None) -> Chunk:
    return Chunk(
        chunk_id=f"laws/law-{law}/sec/{i}",
        text=text or f"Law {law} chunk number {i}",
        source_type="rules",
        chapter="laws",
        part=None,
        law=law,
        law_title="Title",
        section="1. Sec",
        subsections=[],
        page_start=10,
        page_end=11,
        source="IFAB Laws of the Game 2026/27",
        url="https://www.theifab.com/laws-of-the-game-documents/",
        license="© The IFAB 2026.",
    )


@pytest.fixture
def client():
    return QdrantClient(":memory:")


def test_point_id_is_stable_and_distinct():
    assert point_id("laws/law-1/a/0") == point_id("laws/law-1/a/0")
    assert point_id("laws/law-1/a/0") != point_id("laws/law-1/a/1")


def test_indexes_all_chunks_with_payload(client):
    chunks = [make_chunk(i) for i in range(70)]  # more than one batch
    stats = index_chunks(client, FakeEmbedder(), chunks, "t", batch_size=32)
    assert stats.total == 70 and stats.upserted == 70 and stats.deleted_stale == 0

    (point,) = client.retrieve("t", [point_id(chunks[5].chunk_id)], with_vectors=True)
    assert point.payload == chunks[5].payload()
    assert len(point.vector[DENSE_VECTOR]) == 8
    assert point.vector[SPARSE_VECTOR].indices


def test_running_twice_does_not_duplicate(client):
    chunks = [make_chunk(i) for i in range(10)]
    index_chunks(client, FakeEmbedder(), chunks, "t")
    stats = index_chunks(client, FakeEmbedder(), chunks, "t")
    assert stats.total == 10


def test_removed_chunks_are_deleted(client):
    index_chunks(client, FakeEmbedder(), [make_chunk(i) for i in range(10)], "t")
    stats = index_chunks(client, FakeEmbedder(), [make_chunk(i) for i in range(6)], "t")
    assert stats.deleted_stale == 4 and stats.total == 6


def test_changed_text_overwrites_in_place(client):
    index_chunks(client, FakeEmbedder(), [make_chunk(0, text="old text")], "t")
    index_chunks(client, FakeEmbedder(), [make_chunk(0, text="new text")], "t")
    (point,) = client.retrieve("t", [point_id(make_chunk(0).chunk_id)])
    assert point.payload["text"] == "new text"
    assert client.count("t").count == 1


def test_duplicate_chunk_ids_are_rejected(client):
    with pytest.raises(ValueError):
        index_chunks(client, FakeEmbedder(), [make_chunk(0), make_chunk(0)], "t")


def test_law_filter_works_on_integer_field(client):
    chunks = [make_chunk(0, law=11), make_chunk(1, law=12)]
    index_chunks(client, FakeEmbedder(), chunks, "t")
    only_12 = models.Filter(
        must=[models.FieldCondition(key="law", match=models.MatchValue(value=12))]
    )
    points, _ = client.scroll("t", scroll_filter=only_12)
    assert [p.payload["law"] for p in points] == [12]


# --- real models on the real chunks ---------------------------------------------------------


@pytest.fixture(scope="module")
def real_index():
    if not PDF.exists():
        pytest.skip("run: python -m scripts.download_laws")
    from app.retrieval.embeddings import FastEmbedder
    from scripts.build_chunks import build_rules_chunks

    embedder = FastEmbedder(Settings(_env_file=None))
    client = QdrantClient(":memory:")
    chunks = build_rules_chunks(PDF)
    index_chunks(client, embedder, chunks, "rules")
    return client, embedder, chunks


def _top(client, embedder, query: str, using: str, k: int = 5) -> list[dict]:
    dense, sparse = embedder.embed_query(query)
    q = dense if using == DENSE_VECTOR else models.SparseVector(**sparse.__dict__)
    res = client.query_points("rules", query=q, using=using, limit=k, with_payload=True)
    return [p.payload for p in res.points]


@pytest.mark.models
def test_real_index_has_every_chunk(real_index):
    client, embedder, chunks = real_index
    assert client.count("rules").count == len(chunks)
    assert embedder.dense_size == 384


@pytest.mark.models
def test_dense_search_finds_handball_in_law_12(real_index):
    client, embedder, _ = real_index
    top = _top(client, embedder, "when is touching the ball with the arm an offence?", DENSE_VECTOR)
    assert 12 in [p["law"] for p in top]


@pytest.mark.models
def test_bm25_search_finds_jewellery_change(real_index):
    client, embedder, _ = real_index
    top = _top(client, embedder, "jewellery", SPARSE_VECTOR)
    assert any(p["chapter"] == "law_changes" and p["law"] == 4 for p in top)


@pytest.mark.models
def test_bm25_search_finds_offside_law(real_index):
    client, embedder, _ = real_index
    top = _top(client, embedder, "offside position", SPARSE_VECTOR, k=3)
    assert 11 in [p["law"] for p in top]
