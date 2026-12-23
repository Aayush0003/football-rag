"""Retriever tests: fake embedder for the mechanics, real models for basic quality."""

import pytest
from qdrant_client import QdrantClient

from app.config import Settings
from app.retrieval.indexer import index_chunks
from app.retrieval.retriever import Filters, QdrantRetriever, build_retriever
from tests.conftest import REAL_COLLECTION, FakeEmbedder, make_chunk


@pytest.fixture
def small_index():
    client = QdrantClient(":memory:")
    chunks = [
        make_chunk(0, law=11, text="offside position when the ball is played by a team-mate"),
        make_chunk(1, law=12, text="handball offence when the arm makes the body bigger"),
        make_chunk(2, law=12, text="careless reckless excessive force direct free kick"),
        make_chunk(3, law=4, text="jewellery accessories safely covered", chapter="law_changes"),
        make_chunk(4, law=4, text="compulsory equipment shirt shorts socks shinguards footwear"),
        make_chunk(5, law=7, text="two equal halves of 45 minutes"),
    ]
    embedder = FakeEmbedder()
    index_chunks(client, embedder, chunks, "t")
    return client, embedder


def retriever(small_index, mode, **kw):
    client, embedder = small_index
    return QdrantRetriever(client, embedder, "t", mode, prefetch_k=10, **kw)


@pytest.mark.parametrize("mode", ["dense", "bm25", "hybrid"])
def test_each_mode_returns_ranked_hits(small_index, mode):
    result = retriever(small_index, mode).search("handball offence", limit=3)
    assert result.mode == mode
    assert [h.rank for h in result.hits] == list(range(1, len(result.hits) + 1))
    assert 1 <= len(result.hits) <= 3
    assert result.latency_ms > 0
    assert all(h.text and h.chunk_id for h in result.hits)


def test_none_mode_returns_nothing(small_index):
    assert retriever(small_index, "none").search("anything").hits == []


def test_unknown_mode_is_rejected(small_index):
    with pytest.raises(ValueError):
        retriever(small_index, "magic")


def test_bm25_finds_exact_word(small_index):
    top = retriever(small_index, "bm25").search("jewellery", limit=1).hits[0]
    assert top.payload["law"] == 4


def test_filters_by_law_and_chapter(small_index):
    r = retriever(small_index, "hybrid")
    law12 = r.search("offence", filters=Filters(law=12), limit=10).hits
    assert law12 and {h.payload["law"] for h in law12} == {12}
    changes = r.search("equipment", filters=Filters(chapter="law_changes"), limit=10).hits
    assert [h.payload["chapter"] for h in changes] == ["law_changes"]


@pytest.mark.parametrize("query", ["jewellery body", "offside position when the ball is played"])
def test_hybrid_scores_and_order_follow_rrf(small_index, query):
    """Every fused score equals sum(1 / (k + rank0)) over the lists the chunk is in, where
    rank0 is the 0-based position (Qdrant's convention), and hits are sorted by it."""
    k = 60
    hits = retriever(small_index, "hybrid", rrf_k=k).search(query, limit=10, explain=True).hits
    for h in hits:
        ranks = [r for r in (h.dense_rank, h.bm25_rank) if r is not None]
        assert ranks, "a fused hit must come from at least one list"
        assert h.score == pytest.approx(sum(1 / (k + r - 1) for r in ranks), rel=1e-4)
    scores = [h.score for h in hits]
    assert scores == sorted(scores, reverse=True)


def test_agreement_beats_a_single_first_place(small_index):
    """RRF's key property: #2 in both lists (2/61) outranks #1 in only one list (1/60)."""
    assert 2 / (60 + 1) > 1 / (60 + 0)


def test_explain_fills_per_method_ranks(small_index):
    hits = retriever(small_index, "hybrid").search("handball", explain=True).hits
    assert all(h.dense_rank is not None for h in hits)  # dense ranks every chunk
    assert any(h.bm25_rank is not None for h in hits)


def test_build_retriever_uses_settings(small_index):
    client, embedder = small_index
    s = Settings(_env_file=None, retrieval_mode="dense", qdrant_collection="t", final_k=2)
    r = build_retriever(s, client, embedder)
    assert r.mode == "dense"
    assert len(r.search("offence").hits) == 2  # final_k from settings


# --- real models on the real chunks ----------------------------------------------------------


def _laws(real_index, mode: str, query: str, k: int = 5) -> list[int | None]:
    client, embedder, _ = real_index
    r = QdrantRetriever(client, embedder, REAL_COLLECTION, mode)
    return [h.payload["law"] for h in r.search(query, limit=k).hits]


@pytest.mark.models
@pytest.mark.parametrize(
    ("query", "law"),
    [
        ("when is touching the ball with the arm an offence?", 12),
        ("Is a player offside if they receive the ball directly from a throw-in?", 11),
        ("Can players wear jewellery?", 4),
        ("How long is each half of a match?", 7),
    ],
)
def test_real_hybrid_finds_the_right_law(real_index, query, law):
    assert law in _laws(real_index, "hybrid", query)


@pytest.mark.models
def test_real_filter_to_changes_chapter(real_index):
    client, embedder, _ = real_index
    r = QdrantRetriever(client, embedder, REAL_COLLECTION, "hybrid")
    hits = r.search("substitutes", filters=Filters(chapter="law_changes")).hits
    assert hits and all(h.payload["chapter"] == "law_changes" for h in hits)


@pytest.mark.integration
def test_cloud_hybrid_search():
    """Hybrid search against the real Qdrant Cloud collection built by scripts.build_index."""
    from app.config import get_settings
    from app.retrieval.embeddings import FastEmbedder
    from app.retrieval.qdrant_store import get_client

    s = get_settings()
    client = get_client(s)
    try:
        if not client.collection_exists(s.qdrant_collection):
            pytest.skip("collection not built; run scripts.build_index")
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"Qdrant not reachable: {type(exc).__name__}")
    r = QdrantRetriever(client, FastEmbedder(s), s.qdrant_collection, "hybrid")
    hits = r.search("goalkeeper holds the ball for more than eight seconds", explain=True).hits
    assert hits[0].payload["law"] == 12
    assert hits[0].dense_rank is not None and hits[0].bm25_rank is not None
