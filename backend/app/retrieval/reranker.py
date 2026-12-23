"""Second-stage reranking with a cross-encoder, and the hybrid_rerank retriever.

Why a second stage: dense and BM25 each turn the question and the chunk into vectors
separately, then compare the vectors. A cross-encoder reads the question and the chunk
*together* in one model pass, so it can see that "yellow card" in the question matches
"must be cautioned" in the chunk. It is too slow to run over every chunk, so it only
reorders the ~30 candidates hybrid search returns and keeps the best few.
"""

import logging
import time
from dataclasses import replace
from typing import Protocol

from fastembed.rerank.cross_encoder import TextCrossEncoder

from app.config import Settings
from app.retrieval.retriever import Filters, Hit, QdrantRetriever, SearchResult

log = logging.getLogger(__name__)


class Reranker(Protocol):
    def rerank(self, query: str, hits: list[Hit], top_k: int) -> list[Hit]: ...


def apply_scores(hits: list[Hit], scores: list[float], top_k: int) -> list[Hit]:
    """Sort hits by reranker score, keep top_k, renumber ranks (first-stage rank is kept)."""
    if len(scores) != len(hits):
        raise ValueError("one score per hit expected")
    rescored = [
        replace(h, rerank_score=float(s), first_stage_rank=h.rank)
        for h, s in zip(hits, scores, strict=True)
    ]
    rescored.sort(key=lambda h: h.rerank_score, reverse=True)
    return [replace(h, rank=i) for i, h in enumerate(rescored[:top_k], start=1)]


class CrossEncoderReranker:
    def __init__(self, settings: Settings):
        self.model_name = settings.rerank_model
        self.batch_size = settings.rerank_batch_size
        self.model = TextCrossEncoder(
            settings.rerank_model,
            cache_dir=settings.model_cache_dir,
            threads=settings.model_threads,
        )

    def rerank(self, query: str, hits: list[Hit], top_k: int) -> list[Hit]:
        if not hits:
            return []
        texts = [h.text for h in hits]
        scores = list(self.model.rerank(query, texts, batch_size=self.batch_size))
        return apply_scores(hits, scores, top_k)


class RerankingRetriever:
    """hybrid_rerank: hybrid search for `candidates` chunks, then rerank down to `limit`."""

    mode = "hybrid_rerank"

    def __init__(
        self,
        first_stage: QdrantRetriever,
        reranker: Reranker,
        *,
        candidates: int = 30,
        default_limit: int = 6,
    ):
        self.first_stage = first_stage
        self.reranker = reranker
        self.candidates = candidates
        self.default_limit = default_limit

    def search(
        self,
        query: str,
        filters: Filters | None = None,
        limit: int | None = None,
        explain: bool = False,
    ) -> SearchResult:
        limit = limit or self.default_limit
        first = self.first_stage.search(query, filters, max(self.candidates, limit), explain)
        start = time.perf_counter()
        hits = self.reranker.rerank(query, first.hits, limit)
        rerank_ms = (time.perf_counter() - start) * 1000
        total_ms = first.latency_ms + rerank_ms
        log.info(
            "rerank candidates=%d kept=%d rerank_ms=%.0f top=%s",
            len(first.hits),
            len(hits),
            rerank_ms,
            [(h.chunk_id, round(h.rerank_score, 3), h.first_stage_rank) for h in hits[:5]],
        )
        return SearchResult(
            hits,
            self.mode,
            total_ms,
            extra={"retrieve_ms": first.latency_ms, "rerank_ms": rerank_ms},
        )
