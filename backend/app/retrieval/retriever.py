"""Search the rules collection in one of several modes, behind one interface.

Modes (switchable by config so the eval can compare them):
  none    no retrieval (the LLM-only baseline)
  dense   meaning-based search with the bge vector
  bm25    exact-word search with the sparse BM25 vector
  hybrid  both, fused inside Qdrant with Reciprocal Rank Fusion (RRF) in a single query:
          prefetch dense top-N + prefetch BM25 top-N  ->  RRF  ->  top-k
  (hybrid_rerank wraps a hybrid retriever with a reranker; see reranker.py.)

RRF scores a chunk by its rank in each list: sum of 1 / (k + rank), where Qdrant counts
rank from 0 (first place = 1/k). It ignores raw scores, which is the point: a cosine of 0.72
and a BM25 score of 10.9 are not comparable. A chunk both methods rank well beats a chunk
only one method ranks first (#2 in both: 2/61 > #1 in one: 1/60).
"""

import logging
import time
from dataclasses import dataclass, field
from typing import Protocol

from qdrant_client import QdrantClient, models

from app.retrieval.embeddings import Embedder, Sparse
from app.retrieval.qdrant_store import DENSE_VECTOR, SPARSE_VECTOR

log = logging.getLogger(__name__)

SEARCH_MODES = ("none", "dense", "bm25", "hybrid")


@dataclass
class Filters:
    chapter: str | None = None  # "laws" | "law_changes"
    law: int | None = None
    source_type: str | None = None

    def to_qdrant(self) -> models.Filter | None:
        conditions = [
            models.FieldCondition(key=key, match=models.MatchValue(value=value))
            for key, value in vars(self).items()
            if value is not None
        ]
        return models.Filter(must=conditions) if conditions else None


@dataclass
class Hit:
    chunk_id: str
    rank: int  # 1-based position in this result list
    score: float  # score of the mode used (cosine, BM25 or RRF)
    payload: dict
    # Filled when explain=True: where this chunk was in each single-method list.
    dense_rank: int | None = None
    dense_score: float | None = None
    bm25_rank: int | None = None
    bm25_score: float | None = None
    rerank_score: float | None = None  # set by the reranker
    first_stage_rank: int | None = None  # rank before reranking

    @property
    def text(self) -> str:
        return self.payload["text"]


@dataclass
class SearchResult:
    hits: list[Hit]
    mode: str
    latency_ms: float
    extra: dict = field(default_factory=dict)


class Retriever(Protocol):
    mode: str

    def search(
        self,
        query: str,
        filters: Filters | None = None,
        limit: int | None = None,
        explain: bool = False,
    ) -> SearchResult: ...


def _sparse_vector(s: Sparse) -> models.SparseVector:
    return models.SparseVector(indices=s.indices, values=s.values)


class QdrantRetriever:
    def __init__(
        self,
        client: QdrantClient,
        embedder: Embedder,
        collection: str,
        mode: str = "hybrid",
        *,
        default_limit: int = 6,
        prefetch_k: int = 50,
        rrf_k: int = 60,
    ):
        if mode not in SEARCH_MODES:
            raise ValueError(f"unknown mode {mode!r}; expected one of {SEARCH_MODES}")
        self.client = client
        self.embedder = embedder
        self.collection = collection
        self.mode = mode
        self.default_limit = default_limit
        self.prefetch_k = prefetch_k
        self.rrf_k = rrf_k

    # -- building the Qdrant requests ----------------------------------------------------

    def _single(self, using: str, vector, flt, limit: int) -> models.QueryRequest:
        return models.QueryRequest(
            query=vector, using=using, filter=flt, limit=limit, with_payload=True
        )

    def _hybrid(self, dense, sparse, flt, limit: int) -> models.QueryRequest:
        n = max(self.prefetch_k, limit)
        return models.QueryRequest(
            prefetch=[
                models.Prefetch(query=dense, using=DENSE_VECTOR, filter=flt, limit=n),
                models.Prefetch(query=sparse, using=SPARSE_VECTOR, filter=flt, limit=n),
            ],
            query=models.RrfQuery(rrf=models.Rrf(k=self.rrf_k)),
            limit=limit,
            with_payload=True,
        )

    # -- search ---------------------------------------------------------------------------

    def search(
        self,
        query: str,
        filters: Filters | None = None,
        limit: int | None = None,
        explain: bool = False,
    ) -> SearchResult:
        start = time.perf_counter()
        limit = limit or self.default_limit
        if self.mode == "none":
            return SearchResult([], self.mode, 0.0)

        flt = filters.to_qdrant() if filters else None
        dense_q, sparse_q = self.embedder.embed_query(query)
        sparse_q = _sparse_vector(sparse_q)

        main = {
            "dense": lambda: self._single(DENSE_VECTOR, dense_q, flt, limit),
            "bm25": lambda: self._single(SPARSE_VECTOR, sparse_q, flt, limit),
            "hybrid": lambda: self._hybrid(dense_q, sparse_q, flt, limit),
        }[self.mode]()

        requests = [main]
        if explain:  # also fetch each single-method list, in the same round trip
            n = max(self.prefetch_k, limit)
            requests += [
                self._single(DENSE_VECTOR, dense_q, flt, n),
                self._single(SPARSE_VECTOR, sparse_q, flt, n),
            ]
        responses = self.client.query_batch_points(self.collection, requests=requests)

        hits = [
            Hit(chunk_id=p.payload["chunk_id"], rank=i, score=p.score, payload=p.payload)
            for i, p in enumerate(responses[0].points, start=1)
        ]
        if explain:
            _annotate(hits, responses[1].points, "dense")
            _annotate(hits, responses[2].points, "bm25")

        latency_ms = (time.perf_counter() - start) * 1000
        log.info(
            "search mode=%s latency_ms=%.0f filters=%s top=%s",
            self.mode,
            latency_ms,
            filters,
            [(h.chunk_id, round(h.score, 4)) for h in hits[:5]],
        )
        return SearchResult(hits, self.mode, latency_ms)


def _annotate(hits: list[Hit], points, method: str) -> None:
    by_id = {p.payload["chunk_id"]: (rank, p.score) for rank, p in enumerate(points, start=1)}
    for h in hits:
        if h.chunk_id in by_id:
            rank, score = by_id[h.chunk_id]
            setattr(h, f"{method}_rank", rank)
            setattr(h, f"{method}_score", score)


def build_retriever(settings, client: QdrantClient, embedder: Embedder, reranker=None):
    """The retriever for settings.retrieval_mode.

    For hybrid_rerank, pass a reranker or one is created from settings (loads the model).
    """
    mode = settings.retrieval_mode
    first_stage_mode = "hybrid" if mode == "hybrid_rerank" else mode
    base = QdrantRetriever(
        client,
        embedder,
        settings.qdrant_collection,
        first_stage_mode,
        default_limit=settings.final_k,
        prefetch_k=settings.prefetch_k,
        rrf_k=settings.rrf_k,
    )
    if mode != "hybrid_rerank":
        return base

    from app.retrieval.reranker import CrossEncoderReranker, RerankingRetriever

    return RerankingRetriever(
        base,
        reranker or CrossEncoderReranker(settings),
        candidates=settings.fused_k,
        default_limit=settings.final_k,
    )
