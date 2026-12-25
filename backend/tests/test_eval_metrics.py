import math

import pytest

from eval.metrics import (
    first_relevant_rank,
    hit_at_k,
    ndcg_at_k,
    percentile,
    recall_at_k,
    reciprocal_rank,
)

RET = ["a", "b", "c", "d", "e"]


def test_first_rank_and_mrr():
    assert first_relevant_rank(RET, {"c", "e"}) == 3
    assert reciprocal_rank(RET, {"c", "e"}) == pytest.approx(1 / 3)
    assert first_relevant_rank(RET, {"z"}) is None
    assert reciprocal_rank(RET, {"z"}) == 0.0


def test_hit_at_k():
    assert hit_at_k(RET, {"c"}, 2) == 0.0
    assert hit_at_k(RET, {"c"}, 3) == 1.0


def test_recall_counts_share_of_relevant():
    assert recall_at_k(RET, {"a", "d", "z"}, 5) == pytest.approx(2 / 3)
    assert recall_at_k(RET, {"a", "d", "z"}, 1) == pytest.approx(1 / 3)
    assert recall_at_k(RET, set(), 5) == 0.0


def test_ndcg_by_hand():
    # one relevant chunk at rank 1 -> perfect
    assert ndcg_at_k(RET, {"a"}, 10) == 1.0
    # one relevant at rank 3 -> (1/log2 4) / (1/log2 2) = 0.5
    assert ndcg_at_k(RET, {"c"}, 10) == pytest.approx(0.5)
    # two relevant at ranks 2 and 4, ideal is ranks 1 and 2
    dcg = 1 / math.log2(3) + 1 / math.log2(5)
    ideal = 1 + 1 / math.log2(3)
    assert ndcg_at_k(RET, {"b", "d"}, 10) == pytest.approx(dcg / ideal)
    # cut-off ignores anything below k
    assert ndcg_at_k(RET, {"e"}, 3) == 0.0


def test_ndcg_ideal_capped_at_k():
    # 7 relevant chunks but k=1: a relevant chunk first is still perfect
    assert ndcg_at_k(RET, {"a", "b", "c", "d", "e", "f", "g"}, 1) == 1.0


def test_percentile_nearest_rank():
    vals = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
    assert percentile(vals, 50) == 50
    assert percentile(vals, 95) == 100
    assert percentile([], 50) == 0.0
