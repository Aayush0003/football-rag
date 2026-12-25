"""Retrieval eval: run every question through each retrieval mode and score the results.

Usage (from backend/):
    uv run python -m eval.run_eval --mode all                 # Qdrant Cloud, all modes
    uv run python -m eval.run_eval --mode dense,hybrid --index local

--index cloud  uses the real collection (QDRANT_URL); latency includes the network.
--index local  builds an in-memory copy from data/processed/rules_chunks.jsonl (no network).

Writes to eval/results/:
    <dataset>_retrieval.md            summary table, by-category table, failed questions
    <dataset>_retrieval.csv           one row per question x mode (ranks, metrics, latency)
    <dataset>_retrieval_summary.json  overall numbers
(--index local adds "_local" to each name; CI compares against those files, see
eval/check_regression.py.)

The `none` mode has no retrieval, so it is scored on answers only (eval.run_answers, Task 11).
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import logging
import statistics
import subprocess
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from app.config import Settings, get_settings
from eval.dataset import CATEGORIES, EvalQuestion, load_dataset
from eval.metrics import (
    first_relevant_rank,
    hit_at_k,
    ndcg_at_k,
    percentile,
    recall_at_k,
    reciprocal_rank,
)

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "eval" / "results"
CHUNKS = ROOT / "data" / "processed" / "rules_chunks.jsonl"
RETRIEVAL_MODES = ("bm25", "dense", "hybrid", "hybrid_rerank")
DEPTH = 10  # chunks retrieved per question; metrics use cut-offs up to this
KS = (1, 3, 5, 10)

log = logging.getLogger("eval")


@dataclass
class QuestionResult:
    question: EvalQuestion
    mode: str
    retrieved: list[str]
    retrieved_laws: list[int | None]
    latency_ms: float
    metrics: dict[str, float] = field(default_factory=dict)

    @property
    def rank(self) -> int | None:
        return first_relevant_rank(self.retrieved, set(self.question.expected_sources))


def score(q: EvalQuestion, retrieved: list[str], laws: list[int | None]) -> dict[str, float]:
    rel = set(q.expected_sources)
    m = {f"hit@{k}": hit_at_k(retrieved, rel, k) for k in KS}
    m |= {f"recall@{k}": recall_at_k(retrieved, rel, k) for k in (5, 10)}
    m["mrr"] = reciprocal_rank(retrieved, rel)
    m["ndcg@10"] = ndcg_at_k(retrieved, rel, 10)
    m["law@1"] = float(bool(laws) and laws[0] is not None and laws[0] in q.expected_laws)
    return m


METRIC_COLUMNS = ("hit@1", "hit@3", "hit@5", "hit@10", "recall@5", "mrr", "ndcg@10", "law@1")


def summarize(results: list[QuestionResult]) -> dict[str, float]:
    out = {m: statistics.fmean(r.metrics[m] for r in results) for m in METRIC_COLUMNS}
    lat = [r.latency_ms for r in results]
    out |= {"n": len(results), "p50_ms": percentile(lat, 50), "p95_ms": percentile(lat, 95)}
    return out


# --- retrieval -------------------------------------------------------------------------


def build_retrievers(settings: Settings, index: str, modes: list[str]):
    from qdrant_client import QdrantClient

    from app.retrieval.embeddings import FastEmbedder
    from app.retrieval.qdrant_store import get_client
    from app.retrieval.retriever import build_retriever

    embedder = FastEmbedder(settings)
    if index == "local":
        from app.ingest.chunker import Chunk
        from app.retrieval.indexer import index_chunks

        chunks = [Chunk(**json.loads(line)) for line in CHUNKS.open(encoding="utf-8")]
        settings = settings.model_copy(update={"qdrant_collection": "eval_local"})
        client = QdrantClient(":memory:")
        index_chunks(client, embedder, chunks, settings.qdrant_collection)
    else:
        client = get_client(settings)

    reranker = None
    if "hybrid_rerank" in modes:
        from app.retrieval.reranker import CrossEncoderReranker

        reranker = CrossEncoderReranker(settings)
    return {
        m: build_retriever(
            settings.model_copy(update={"retrieval_mode": m}), client, embedder, reranker
        )
        for m in modes
    }


def search_with_retry(retriever, question: str, attempts: int = 4):
    """Qdrant Cloud occasionally drops a connection; retry a few times before giving up."""
    for attempt in range(1, attempts + 1):
        try:
            return retriever.search(question, limit=DEPTH)
        except Exception as e:  # network errors come wrapped in several client types
            if attempt == attempts:
                raise
            wait = 2**attempt
            log.warning("search failed (%s), retry %d in %ds", type(e).__name__, attempt, wait)
            time.sleep(wait)


def run(questions: list[EvalQuestion], retrievers: dict) -> list[QuestionResult]:
    results = []
    for mode, retriever in retrievers.items():
        search_with_retry(retriever, "warm up the models and connection")  # not timed
        for q in questions:
            res = search_with_retry(retriever, q.question)
            ids = [h.chunk_id for h in res.hits]
            laws = [h.payload.get("law") for h in res.hits]
            results.append(QuestionResult(q, mode, ids, laws, res.latency_ms, score(q, ids, laws)))
        log.info("%s done", mode)
    return results


# --- reporting -------------------------------------------------------------------------


def git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=ROOT
        )
        return out.stdout.strip() or "unknown"
    except OSError:
        return "unknown"


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:8]


def pct(x: float) -> str:
    return f"{x * 100:.1f}"


def markdown_report(
    results: list[QuestionResult], modes: list[str], meta: dict, overall: dict, by_cat: dict
) -> str:
    lines = [
        f"# Retrieval eval: {meta['dataset']}",
        "",
        f"Run {meta['date']} · commit `{meta['commit']}` · dataset hash `{meta['dataset_hash']}` · "
        f"index `{meta['index']}` · {meta['n_questions']} answerable questions "
        f"({meta['n_unanswerable']} unanswerable ones are scored in the answer eval)",
        "",
        f"Settings: dense `{meta['dense_model']}`, sparse `{meta['sparse_model']}`, "
        f"reranker `{meta['rerank_model']}`; prefetch {meta['prefetch_k']} per method, "
        f"RRF k={meta['rrf_k']}, rerank candidates {meta['fused_k']}.",
        "",
        "## Overall",
        "",
        "Hit@k = a correct chunk is in the top k. Recall@5 = share of all correct chunks in "
        "the top 5. Law@1 = the top chunk is at least from the right Law. "
        "Scores in %, MRR and nDCG ×100. Retrieval runs on local models and free-tier Qdrant, "
        "so it costs $0 per query; answer cost is measured in the answer eval.",
        "",
        "| mode | Hit@1 | Hit@3 | Hit@5 | Hit@10 | Recall@5 | MRR | nDCG@10 | Law@1 "
        "| p50 ms | p95 ms |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for m in modes:
        o = overall[m]
        lines.append(
            f"| {m} | "
            + " | ".join(pct(o[c]) for c in METRIC_COLUMNS)
            + f" | {o['p50_ms']:.0f} | {o['p95_ms']:.0f} |"
        )

    lines += ["", "## Hit@5 by category", ""]
    cats = [c for c in CATEGORIES if any(c in by_cat[m] for m in modes)]
    lines.append("| category | n | " + " | ".join(modes) + " |")
    lines.append("|---|---|" + "---|" * len(modes))
    for c in cats:
        n = int(by_cat[modes[0]][c]["n"])
        lines.append(
            f"| {c} | {n} | " + " | ".join(pct(by_cat[m][c]["hit@5"]) for m in modes) + " |"
        )

    lines += ["", "## MRR by category", ""]
    lines.append("| category | " + " | ".join(modes) + " |")
    lines.append("|---|" + "---|" * len(modes))
    for c in cats:
        lines.append(f"| {c} | " + " | ".join(pct(by_cat[m][c]["mrr"]) for m in modes) + " |")

    lines += [
        "",
        "## Questions missed (no correct chunk in the top 5)",
        "",
        "Rank = position of the first correct chunk in the top 10 (– = not found). "
        "Rows are questions missed by at least one mode.",
        "",
        "| id | question | " + " | ".join(modes) + " |",
        "|---|---|" + "---|" * len(modes),
    ]
    table: dict[str, dict[str, QuestionResult]] = defaultdict(dict)
    for r in results:
        table[r.question.id][r.mode] = r
    for qid, row in table.items():
        if all(row[m].metrics["hit@5"] == 1 for m in modes):
            continue
        q = row[modes[0]].question
        cells = []
        for m in modes:
            rank = row[m].rank
            cell = str(rank) if rank else "–"
            cells.append(f"**{cell}**" if row[m].metrics["hit@5"] == 0 else cell)
        lines.append(f"| {qid} | {q.question.replace('|', '/')} | " + " | ".join(cells) + " |")
    lines.append("")
    return "\n".join(lines)


def write_outputs(results, modes, meta, out_dir: Path) -> tuple[Path, dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    overall = {m: summarize([r for r in results if r.mode == m]) for m in modes}
    by_cat: dict[str, dict] = {}
    for m in modes:
        groups = defaultdict(list)
        for r in results:
            if r.mode == m:
                groups[r.question.category].append(r)
        by_cat[m] = {c: summarize(rs) for c, rs in groups.items()}

    stem = f"{meta['dataset']}_retrieval" + ("_local" if meta["index"] == "local" else "")
    md = out_dir / f"{stem}.md"
    md.write_text(markdown_report(results, modes, meta, overall, by_cat), encoding="utf-8")

    with (out_dir / f"{stem}.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "category", "mode", "first_rank", *METRIC_COLUMNS, "latency_ms", "top5"])
        for r in results:
            w.writerow(
                [r.question.id, r.question.category, r.mode, r.rank or ""]
                + [f"{r.metrics[c]:.4f}" for c in METRIC_COLUMNS]
                + [f"{r.latency_ms:.1f}", " ".join(r.retrieved[:5])]
            )

    summary = {"meta": meta, "overall": overall, "by_category": by_cat}
    (out_dir / f"{stem}_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return md, summary


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument(
        "--mode", default="all", help="all, or a comma list of " + "/".join(RETRIEVAL_MODES)
    )
    p.add_argument("--dataset", default="rules_v1")
    p.add_argument("--index", choices=("cloud", "local"), default="cloud")
    p.add_argument("--out", type=Path, default=RESULTS_DIR)
    args = p.parse_args(argv)

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    log.setLevel(logging.INFO)
    modes = list(RETRIEVAL_MODES) if args.mode == "all" else args.mode.split(",")
    if "none" in modes:
        modes.remove("none")
        log.info("'none' has no retrieval; it is scored in the answer eval")
    unknown = set(modes) - set(RETRIEVAL_MODES)
    if unknown:
        p.error(f"unknown mode(s): {', '.join(sorted(unknown))}")

    all_questions = load_dataset(args.dataset)
    questions = [q for q in all_questions if q.answerable]
    s = get_settings()
    dataset_path = Path(args.dataset)
    if not dataset_path.suffix:
        dataset_path = ROOT / "eval" / "datasets" / f"{args.dataset}.jsonl"
    meta = {
        "dataset": dataset_path.stem,
        "dataset_hash": file_hash(dataset_path),
        "date": dt.datetime.now().strftime("%Y-%m-%d %H:%M"),
        "commit": git_commit(),
        "index": args.index,
        "n_questions": len(questions),
        "n_unanswerable": len(all_questions) - len(questions),
        "depth": DEPTH,
        **{
            k: getattr(s, k)
            for k in (
                "dense_model",
                "sparse_model",
                "rerank_model",
                "prefetch_k",
                "rrf_k",
                "fused_k",
            )
        },
    }

    retrievers = build_retrievers(s, args.index, modes)
    results = run(questions, retrievers)
    md, summary = write_outputs(results, modes, meta, args.out)

    shown = md.relative_to(ROOT) if md.is_relative_to(ROOT) else md
    print(f"\n{len(questions)} questions · index {args.index} · report: {shown}\n")
    print(f"{'mode':14} {'Hit@1':>6} {'Hit@5':>6} {'MRR':>6} {'nDCG10':>7} {'p50 ms':>7}")
    for m in modes:
        o = summary["overall"][m]
        print(
            f"{m:14} {pct(o['hit@1']):>6} {pct(o['hit@5']):>6} {pct(o['mrr']):>6} "
            f"{pct(o['ndcg@10']):>7} {o['p50_ms']:>7.0f}"
        )


if __name__ == "__main__":
    main()
