"""Retrieval metrics with binary relevance: a retrieved chunk is relevant if it is listed in
the question's expected_sources.

- hit@k      1 if any relevant chunk is in the top k, else 0 (often called "recall@k" in RAG)
- recall@k   share of the relevant chunks that appear in the top k
- mrr        1 / rank of the first relevant chunk (0 if none in the list)
- ndcg@k     rewards relevant chunks near the top; 1.0 = all relevant chunks ranked first
"""

from __future__ import annotations

import math
from collections.abc import Sequence


def first_relevant_rank(retrieved: Sequence[str], relevant: set[str]) -> int | None:
    return next((i for i, cid in enumerate(retrieved, start=1) if cid in relevant), None)


def hit_at_k(retrieved: Sequence[str], relevant: set[str], k: int) -> float:
    return float(any(cid in relevant for cid in retrieved[:k]))


def recall_at_k(retrieved: Sequence[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    return len(relevant & set(retrieved[:k])) / len(relevant)


def reciprocal_rank(retrieved: Sequence[str], relevant: set[str]) -> float:
    rank = first_relevant_rank(retrieved, relevant)
    return 1 / rank if rank else 0.0


def ndcg_at_k(retrieved: Sequence[str], relevant: set[str], k: int) -> float:
    dcg = sum(1 / math.log2(i + 1) for i, cid in enumerate(retrieved[:k], 1) if cid in relevant)
    ideal = sum(1 / math.log2(i + 1) for i in range(1, min(len(relevant), k) + 1))
    return dcg / ideal if ideal else 0.0


def percentile(values: Sequence[float], p: float) -> float:
    """Nearest-rank percentile (p in 0..100)."""
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = max(0, math.ceil(p / 100 * len(ordered)) - 1)
    return ordered[idx]
