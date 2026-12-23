"""Measure the backend's memory step by step, against Render's free tier (512 MB).

Loads what the API process will hold (app, dense + BM25 + reranker models), then runs
real hybrid_rerank queries against Qdrant, printing resident memory (RSS) after each step.

Usage:  uv run python -m scripts.measure_memory [--queries 20]
Note: numbers from macOS/arm64 are an estimate for Render (Linux/x86-64); re-check in
Docker before deploying.
"""

import argparse
import os
import resource
import statistics
import subprocess
import sys
import time

RENDER_LIMIT_MB = 512


def rss_mb() -> float:
    out = subprocess.run(["ps", "-o", "rss=", "-p", str(os.getpid())], capture_output=True)
    return int(out.stdout.strip()) / 1024  # ps reports KB


def peak_mb() -> float:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 1024 / 1024 if sys.platform == "darwin" else peak / 1024  # bytes vs KB


def step(label: str) -> None:
    now = rss_mb()
    flag = "  <-- over Render limit" if now > RENDER_LIMIT_MB else ""
    print(f"{label:42} RSS {now:6.0f} MB   peak {peak_mb():6.0f} MB{flag}")


QUERIES = [
    "When does a reckless tackle get a yellow card?",
    "Can players wear jewellery?",
    "What happens if the goalkeeper holds the ball for more than eight seconds?",
    "Is a player offside if they receive the ball directly from a throw-in?",
    "How long does each half last?",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--queries", type=int, default=20)
    n = parser.parse_args().queries

    step("python started")
    from app.config import get_settings
    from app.main import app  # noqa: F401  (the FastAPI app, as the server would load it)
    from app.retrieval.qdrant_store import get_client

    s = get_settings()
    client = get_client(s)
    step("app + qdrant client imported")

    from fastembed import SparseTextEmbedding, TextEmbedding

    from app.retrieval.embeddings import FastEmbedder

    step("fastembed / onnxruntime imported")
    embedder = FastEmbedder(s)
    step(f"+ dense + bm25 models ({s.dense_model})")

    from app.retrieval.reranker import CrossEncoderReranker

    reranker = CrossEncoderReranker(s)
    step(f"+ reranker ({s.rerank_model})")

    from app.retrieval.retriever import build_retriever

    retriever = build_retriever(
        s.model_copy(update={"retrieval_mode": "hybrid_rerank"}), client, embedder, reranker
    )
    rerank_ms, total_ms = [], []
    for i in range(n):
        res = retriever.search(QUERIES[i % len(QUERIES)])
        rerank_ms.append(res.extra["rerank_ms"])
        total_ms.append(res.latency_ms)
    step(f"after {n} hybrid_rerank queries")

    print(
        f"\nlatency per query (median): total {statistics.median(total_ms):.0f} ms, "
        f"of which rerank {statistics.median(rerank_ms):.0f} ms "
        f"({s.fused_k} candidates -> {s.final_k})"
    )
    headroom = RENDER_LIMIT_MB - peak_mb()
    print(f"peak {peak_mb():.0f} MB of {RENDER_LIMIT_MB} MB -> headroom {headroom:.0f} MB")
    del TextEmbedding, SparseTextEmbedding  # imported only to time/measure the import
    time.sleep(0)


if __name__ == "__main__":
    main()
