"""Quick side-by-side of dense / bm25 / hybrid / hybrid_rerank on a handful of questions.

A sanity check while building, NOT the evaluation (that lives in eval/ with a hand-checked
question set). For each question: rank of the first chunk from the expected Law (- = not in
top k), per mode.

Usage:  uv run python -m scripts.compare_retrieval [--k 10]
"""

import argparse
import statistics

from app.config import get_settings
from app.retrieval.embeddings import FastEmbedder
from app.retrieval.qdrant_store import get_client
from app.retrieval.retriever import build_retriever

# (question, expected law, kind) — kind hints which method should find it easily.
QUESTIONS = [
    ("What happens if the goalkeeper holds the ball for more than eight seconds?", 12, "change"),
    ("Is a player offside if they receive the ball directly from a throw-in?", 11, "keyword"),
    ("How quickly must a substituted player leave the field?", 3, "change"),
    ("Can players wear jewellery?", 4, "keyword"),
    ("What is the fewest number of players a team can have to start a game?", 3, "paraphrase"),
    ("What if the keeper steps off the line before a penalty is kicked?", 14, "paraphrase"),
    ("How wide and how high is the goal?", 1, "paraphrase"),
    ("What does DOGSO mean and when is it a sending-off?", 12, "keyword"),
    ("How long does each half last?", 7, "paraphrase"),
    ("What happens if a team takes too long to take a throw-in?", 15, "change"),
    ("Can a goal be scored directly from the kick-off?", 8, "paraphrase"),
    ("How is the winner decided if the score is level after extra time?", 10, "paraphrase"),
    ("What is the circumference of the ball?", 2, "keyword"),
    ("When does a reckless tackle get a yellow card?", 12, "paraphrase"),
]
MODES = ("dense", "bm25", "hybrid", "hybrid_rerank")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=10)
    k = parser.parse_args().k

    s = get_settings()
    client, embedder = get_client(s), FastEmbedder(s)
    retrievers = {
        m: build_retriever(s.model_copy(update={"retrieval_mode": m}), client, embedder)
        for m in MODES
    }
    embedder.embed_query("warm up")  # load models before timing

    ranks: dict[str, list[int | None]] = {m: [] for m in MODES}
    latency: dict[str, list[float]] = {m: [] for m in MODES}
    print(
        f"{'question':62} {'law':>3}  {'kind':10} "
        + " ".join(f"{m.replace('hybrid_rerank', 'h+rr'):>6}" for m in MODES)
    )
    for question, law, kind in QUESTIONS:
        row = []
        for m, r in retrievers.items():
            res = r.search(question, limit=k)
            latency[m].append(res.latency_ms)
            rank = next((h.rank for h in res.hits if h.payload["law"] == law), None)
            ranks[m].append(rank)
            row.append(f"{rank if rank else '-':>6}")
        print(f"{question[:62]:62} {law:>3}  {kind:10} " + " ".join(row))

    print("\nrank 1 = correct Law first; '-' = not in top", k)
    for m in MODES:
        found = [r for r in ranks[m] if r]
        top1 = sum(r == 1 for r in found)
        top3 = sum(r <= 3 for r in found)
        mrr = sum(1 / r for r in found) / len(QUESTIONS)
        print(
            f"{m:13} top-1 {top1:2}/{len(QUESTIONS)}  top-3 {top3:2}/{len(QUESTIONS)}  "
            f"MRR {mrr:.2f}  median latency {statistics.median(latency[m]):.0f} ms"
        )


if __name__ == "__main__":
    main()
