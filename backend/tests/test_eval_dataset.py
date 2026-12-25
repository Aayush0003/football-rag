import json
from collections import Counter
from pathlib import Path

import pytest

from eval.dataset import IDK, EvalQuestion, load_dataset, validate

CHUNKS = Path(__file__).resolve().parents[1] / "data/processed/rules_chunks.jsonl"


@pytest.fixture(scope="module")
def v1():
    return load_dataset("rules_v1")


def test_v1_loads_and_is_valid(v1):
    assert validate(v1) == []


def test_v1_size_and_balance(v1):
    counts = Counter(q.category for q in v1)
    assert 50 <= len(v1) <= 75
    assert 10 <= counts["law_changes_2026"] <= 15  # CLAUDE.md requirement
    assert counts["unanswerable"] >= 5
    assert all(counts[c] >= 4 for c in counts)
    assert all(q.phase == 1 for q in v1)


@pytest.mark.skipif(not CHUNKS.exists(), reason="run scripts/build_chunks.py first")
def test_v1_sources_exist_in_current_chunks(v1):
    """Fails if re-chunking renamed a chunk the eval depends on."""
    ids = {json.loads(line)["chunk_id"] for line in CHUNKS.open()}
    assert validate(v1, ids) == []


def test_law_change_questions_cite_the_change_chapter(v1):
    for q in v1:
        if q.category == "law_changes_2026":
            assert any(s.startswith("law_changes/") for s in q.expected_sources), q.id


def q(**kw) -> EvalQuestion:
    base = dict(
        id="x",
        question="Q?",
        expected_sources=("laws/law-12/a/0",),
        reference_answer="A",
        category="basic",
        phase=1,
        answerable=True,
    )
    return EvalQuestion(**(base | kw))


def test_validate_catches_problems():
    problems = validate(
        [
            q(id="a"),
            q(id="a", question="other"),  # duplicate id
            q(id="b", question="q?"),  # duplicate question (case-insensitive)
            q(id="c", question="c", category="nope"),
            q(id="d", question="d", expected_sources=()),
            q(id="e", question="e", category="unanswerable", answerable=False),
            q(id="f", question="f", expected_sources=("laws/x", "laws/x")),
        ],
        known_chunk_ids={"laws/law-12/a/0"},
    )
    text = "\n".join(problems)
    for expected in (
        "duplicate id: a",
        "duplicate question: q?",
        "c: unknown category",
        "d: answerable but has no",
        "e: unanswerable must have",
        "f: repeated expected_sources",
        "f: unknown chunk id laws/x",
    ):
        assert expected in text


def test_unanswerable_is_valid():
    ok = q(
        id="u", category="unanswerable", answerable=False, expected_sources=(), reference_answer=IDK
    )
    assert validate([ok]) == []


def test_helpers():
    x = q(expected_sources=("law_changes/details/law-3/s/0", "laws/law-12/a/0"))
    assert x.primary_source == "law_changes/details/law-3/s/0"
    assert x.expected_laws == {3, 12}


def test_bad_line_reports_line_number(tmp_path):
    p = tmp_path / "bad.jsonl"
    p.write_text('{"id": "x"}\n')
    with pytest.raises(ValueError, match="line 1"):
        load_dataset(p)
