"""Load and check versioned eval question sets (eval/datasets/*.jsonl)."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

DATASETS_DIR = Path(__file__).resolve().parent / "datasets"
CATEGORIES = (
    "basic",
    "edge_case",
    "paraphrase",
    "law_changes_2026",
    "multi_source",
    "unanswerable",
)
IDK = "I don't know based on the Laws of the Game."


@dataclass(frozen=True)
class EvalQuestion:
    id: str
    question: str
    expected_sources: tuple[str, ...]  # every listed chunk counts as relevant
    reference_answer: str
    category: str
    phase: int
    answerable: bool

    @property
    def primary_source(self) -> str | None:
        """The first listed chunk: the one that best answers the question on its own."""
        return self.expected_sources[0] if self.expected_sources else None

    @property
    def expected_laws(self) -> set[int]:
        """Law numbers named in the expected chunk ids (e.g. 'laws/law-12/...' -> 12)."""
        laws = set()
        for cid in self.expected_sources:
            for part in cid.split("/"):
                if part.startswith("law-") and part[4:].isdigit():
                    laws.add(int(part[4:]))
        return laws


def load_dataset(name_or_path: str | Path = "rules_v1") -> list[EvalQuestion]:
    path = Path(name_or_path)
    if not path.suffix:
        path = DATASETS_DIR / f"{name_or_path}.jsonl"
    questions = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            d = json.loads(line)
            questions.append(
                EvalQuestion(
                    id=d["id"],
                    question=d["question"],
                    expected_sources=tuple(d["expected_sources"]),
                    reference_answer=d["reference_answer"],
                    category=d["category"],
                    phase=int(d["phase"]),
                    answerable=bool(d["answerable"]),
                )
            )
        except (json.JSONDecodeError, KeyError, TypeError) as e:
            raise ValueError(f"{path.name} line {n}: {e!r}") from e
    return questions


def validate(questions: list[EvalQuestion], known_chunk_ids: set[str] | None = None) -> list[str]:
    """Return a list of problems (empty = valid)."""
    problems = []
    for key, label in ((lambda q: q.id, "id"), (lambda q: q.question.lower().strip(), "question")):
        dupes = [v for v, c in Counter(key(q) for q in questions).items() if c > 1]
        problems += [f"duplicate {label}: {v}" for v in dupes]
    for q in questions:
        if q.category not in CATEGORIES:
            problems.append(f"{q.id}: unknown category {q.category!r}")
        if q.answerable and not q.expected_sources:
            problems.append(f"{q.id}: answerable but has no expected_sources")
        if not q.answerable and (q.expected_sources or q.reference_answer != IDK):
            problems.append(f"{q.id}: unanswerable must have no sources and the IDK answer")
        if (q.category == "unanswerable") == q.answerable:
            problems.append(f"{q.id}: category/answerable mismatch")
        if len(set(q.expected_sources)) != len(q.expected_sources):
            problems.append(f"{q.id}: repeated expected_sources")
        if known_chunk_ids is not None:
            for cid in q.expected_sources:
                if cid not in known_chunk_ids:
                    problems.append(f"{q.id}: unknown chunk id {cid}")
    return problems
