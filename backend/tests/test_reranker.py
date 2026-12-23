"""Reranker tests: fake rerankers for the mechanics, the real cross-encoder for behaviour."""

import pytest
from qdrant_client import QdrantClient

from app.config import Settings
from app.retrieval.indexer import index_chunks
from app.retrieval.reranker import RerankingRetriever, apply_scores
from app.retrieval.retriever import Filters, Hit, QdrantRetriever, build_retriever
from tests.conftest import REAL_COLLECTION, FakeEmbedder, make_chunk


def hit(i: int, text: str = "") -> Hit:
    return Hit(chunk_id=f"c{i}", rank=i, score=1 / i, payload={"text": text or f"chunk {i}"})


class KeywordReranker:
    """Scores a hit by how many query words its text contains; records what it was given."""

    def __init__(self):
        self.seen: list[Hit] = []

    def rerank(self, query, hits, top_k):
        self.seen = hits
        words = set(query.lower().split())
        scores = [len(words & set(h.text.lower().split())) for h in hits]
        return apply_scores(hits, scores, top_k)


# --- apply_scores -------------------------------------------------------------------------


def test_apply_scores_sorts_keeps_top_k_and_renumbers():
    hits = [hit(1), hit(2), hit(3), hit(4)]
    out = apply_scores(hits, [0.1, 0.9, 0.5, -2.0], top_k=3)
    assert [h.chunk_id for h in out] == ["c2", "c3", "c1"]
    assert [h.rank for h in out] == [1, 2, 3]
    assert [h.first_stage_rank for h in out] == [2, 3, 1]
    assert [h.rerank_score for h in out] == [0.9, 0.5, 0.1]


def test_apply_scores_does_not_change_the_input():
    hits = [hit(1), hit(2)]
    apply_scores(hits, [0.0, 1.0], top_k=2)
    assert [h.rank for h in hits] == [1, 2] and hits[0].rerank_score is None


def test_apply_scores_needs_one_score_per_hit():
    with pytest.raises(ValueError):
        apply_scores([hit(1), hit(2)], [1.0], top_k=2)


# --- RerankingRetriever ---------------------------------------------------------------------


@pytest.fixture
def small():
    client = QdrantClient(":memory:")
    texts = [
        "offside position when the ball is played by a team-mate",
        "handball offence when the arm makes the body bigger",
        "careless reckless excessive force direct free kick",
        "jewellery accessories safely covered",
        "compulsory equipment shirt shorts socks shinguards footwear",
        "two equal halves of 45 minutes",
        "reckless challenge must be cautioned",
    ]
    chunks = [make_chunk(i, law=i + 1, text=t) for i, t in enumerate(texts)]
    embedder = FakeEmbedder()
    index_chunks(client, embedder, chunks, "t")
    return QdrantRetriever(client, embedder, "t", "hybrid", prefetch_k=20)


def test_reranking_retriever_passes_candidates_and_keeps_limit(small):
    reranker = KeywordReranker()
    r = RerankingRetriever(small, reranker, candidates=5, default_limit=2)
    result = r.search("reckless challenge cautioned")
    assert result.mode == "hybrid_rerank"
    assert len(reranker.seen) == 5  # first stage fetched `candidates` chunks
    assert len(result.hits) == 2
    assert result.hits[0].rerank_score >= result.hits[1].rerank_score
    assert set(result.extra) == {"retrieve_ms", "rerank_ms"}
    assert result.latency_ms >= result.extra["rerank_ms"]


def test_reranking_retriever_reorders(small):
    r = RerankingRetriever(small, KeywordReranker(), candidates=7, default_limit=1)
    top = r.search("reckless challenge must be cautioned").hits[0]
    assert top.text == "reckless challenge must be cautioned"
    assert top.first_stage_rank is not None


def test_reranking_retriever_respects_filters_and_explain(small):
    r = RerankingRetriever(small, KeywordReranker(), candidates=7)
    hits = r.search("offence", filters=Filters(law=2), explain=True).hits
    assert [h.payload["law"] for h in hits] == [2]
    assert hits[0].dense_rank is not None


def test_empty_first_stage_gives_empty_result(small):
    r = RerankingRetriever(small, KeywordReranker(), candidates=5)
    assert r.search("nothing", filters=Filters(law=999)).hits == []


def test_build_retriever_hybrid_rerank(small):
    s = Settings(_env_file=None, retrieval_mode="hybrid_rerank", qdrant_collection="t")
    r = build_retriever(s, small.client, small.embedder, reranker=KeywordReranker())
    assert isinstance(r, RerankingRetriever)
    assert r.first_stage.mode == "hybrid"
    assert r.candidates == s.fused_k and r.default_limit == s.final_k


# --- the real cross-encoder -----------------------------------------------------------------


@pytest.fixture(scope="module")
def real_reranker():
    from app.retrieval.reranker import CrossEncoderReranker

    return CrossEncoderReranker(Settings(_env_file=None))


@pytest.mark.models
def test_real_reranker_prefers_the_relevant_text(real_reranker):
    hits = [
        hit(1, "A goal may be scored directly from a corner kick."),
        hit(2, "The ball must be spherical and made of suitable material."),
        hit(
            3,
            "Reckless is when a player acts with disregard to the danger to an opponent "
            "and must be cautioned.",
        ),
    ]
    out = real_reranker.rerank("When does a reckless tackle get a yellow card?", hits, top_k=3)
    assert out[0].chunk_id == "c3"


@pytest.mark.models
def test_real_hybrid_rerank_fixes_yellow_card_vs_cautioned(real_index, real_reranker):
    """Documented in eval/failure_notes.md: hybrid ranks Law 12 #6, rerank brings it up."""
    client, embedder, _ = real_index
    base = QdrantRetriever(client, embedder, REAL_COLLECTION, "hybrid")
    r = RerankingRetriever(base, real_reranker, candidates=30, default_limit=6)
    laws = [
        h.payload["law"] for h in r.search("When does a reckless tackle get a yellow card?").hits
    ]
    assert 12 in laws[:3]
