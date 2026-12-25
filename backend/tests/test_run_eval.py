"""The eval runner end to end with a fake retriever: no models, no network."""

import csv
import json

import pytest

from app.retrieval.retriever import Hit, SearchResult
from eval import run_eval
from eval.dataset import EvalQuestion


def q(id, sources, category="basic", question=None):
    return EvalQuestion(
        id=id,
        question=question or f"question {id}?",
        expected_sources=tuple(sources),
        reference_answer="A",
        category=category,
        phase=1,
        answerable=True,
    )


QUESTIONS = [
    q("q1", ["laws/law-3/a/0"]),
    q("q2", ["laws/law-12/b/0", "law_changes/x/law-12/b/0"], category="law_changes_2026"),
]


class FakeRetriever:
    """Returns a fixed ranking per question text."""

    def __init__(self, mode, rankings, fail_first=0):
        self.mode = mode
        self.rankings = rankings
        self.fail_first = fail_first
        self.calls = 0

    def search(self, query, filters=None, limit=None, explain=False):
        self.calls += 1
        if self.calls <= self.fail_first:
            raise ConnectionError("dropped")
        ids = self.rankings.get(query, ["laws/law-1/z/0"])[:limit]
        hits = [
            Hit(cid, i, 1.0 / i, {"law": int(cid.split("law-")[1].split("/")[0])})
            for i, cid in enumerate(ids, 1)
        ]
        return SearchResult(hits, self.mode, latency_ms=5.0 * len(query) / 10)


def retrievers():
    good = {
        "question q1?": ["laws/law-3/a/0", "laws/law-1/z/0"],
        "question q2?": ["laws/law-12/c/0", "law_changes/x/law-12/b/0", "laws/law-12/b/0"],
    }
    bad = {"question q1?": ["laws/law-1/z/0"], "question q2?": ["laws/law-12/c/0"]}
    return {"dense": FakeRetriever("dense", good), "bm25": FakeRetriever("bm25", bad)}


def test_run_scores_each_question_and_mode():
    results = run_eval.run(QUESTIONS, retrievers())
    by = {(r.question.id, r.mode): r for r in results}
    assert len(results) == 4
    assert by["q1", "dense"].metrics["hit@1"] == 1.0
    assert by["q2", "dense"].rank == 2
    assert by["q2", "dense"].metrics["mrr"] == 0.5
    assert by["q2", "dense"].metrics["recall@5"] == 1.0
    assert by["q2", "dense"].metrics["law@1"] == 1.0  # wrong chunk, right Law
    assert by["q1", "bm25"].metrics["hit@10"] == 0.0
    assert by["q1", "bm25"].metrics["law@1"] == 0.0


def test_warm_up_query_not_counted():
    rs = retrievers()
    run_eval.run(QUESTIONS, rs)
    assert rs["dense"].calls == len(QUESTIONS) + 1


def test_retry_on_dropped_connection(monkeypatch):
    monkeypatch.setattr(run_eval.time, "sleep", lambda s: None)
    r = FakeRetriever("dense", {}, fail_first=2)
    assert run_eval.search_with_retry(r, "x").hits
    r = FakeRetriever("dense", {}, fail_first=9)
    with pytest.raises(ConnectionError):
        run_eval.search_with_retry(r, "x", attempts=3)


def test_outputs(tmp_path):
    modes = ["bm25", "dense"]
    results = run_eval.run(QUESTIONS, retrievers())
    meta = dict(
        dataset="toy",
        dataset_hash="abc",
        date="2026-12-25 10:00",
        commit="deadbee",
        index="cloud",
        n_questions=2,
        n_unanswerable=0,
        depth=10,
        dense_model="d",
        sparse_model="s",
        rerank_model="r",
        prefetch_k=50,
        rrf_k=60,
        fused_k=30,
    )
    md, summary = run_eval.write_outputs(results, modes, meta, tmp_path)

    assert summary["overall"]["dense"]["hit@5"] == 1.0
    assert summary["overall"]["bm25"]["hit@5"] == 0.0
    assert summary["overall"]["dense"]["mrr"] == pytest.approx(0.75)
    assert summary["by_category"]["dense"]["law_changes_2026"]["n"] == 1
    assert json.loads((tmp_path / "toy_retrieval_summary.json").read_text()) == summary

    text = md.read_text()
    assert "| dense | 50.0 | 100.0 | 100.0 | 100.0 |" in text
    assert "| q1 | question q1? | **–** | 1 |" in text  # missed by bm25 only

    rows = list(csv.DictReader((tmp_path / "toy_retrieval.csv").open()))
    assert len(rows) == 4
    assert {r["mode"] for r in rows} == set(modes)


def test_cli_rejects_unknown_mode():
    with pytest.raises(SystemExit):
        run_eval.main(["--mode", "dense,nope"])


def test_main_writes_outside_the_repo(tmp_path, monkeypatch, capsys):
    """CI writes the report to a temp dir outside the repo (this crashed the first CI run)."""
    monkeypatch.setattr(run_eval, "load_dataset", lambda name: QUESTIONS)
    monkeypatch.setattr(run_eval, "build_retrievers", lambda s, index, modes: retrievers())
    run_eval.main(["--mode", "bm25,dense", "--index", "local", "--out", str(tmp_path)])
    assert (tmp_path / "rules_v1_retrieval_local_summary.json").exists()
    assert str(tmp_path) in capsys.readouterr().out
