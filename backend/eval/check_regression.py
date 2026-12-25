"""Fail (exit 1) if retrieval got worse than the committed baseline.

CI runs `eval.run_eval --index local --out <tmp>` and then:
    uv run python -m eval.check_regression <tmp>/rules_v1_retrieval_local_summary.json

The baseline is eval/results/rules_v1_retrieval_local_summary.json (same in-memory index, so
like is compared with like). After an intended change, re-run the local eval without --out
and commit the new baseline together with the change.

Tolerance: 2 points, a little more than one question out of 62 (1.6 points), so a tie that
breaks differently on another CPU doesn't fail the build, but a real drop does.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results"
DEFAULT_BASELINE = RESULTS / "rules_v1_retrieval_local_summary.json"
CHECKED = ("hit@1", "hit@5", "mrr")
TOLERANCE = 0.02


def compare(current: dict, baseline: dict, tolerance: float = TOLERANCE) -> list[str]:
    """Return the problems found (empty = no regression)."""
    problems = []
    cur_hash = current["meta"]["dataset_hash"]
    base_hash = baseline["meta"]["dataset_hash"]
    if cur_hash != base_hash:
        problems.append(
            f"dataset changed ({base_hash} -> {cur_hash}): re-run "
            "`python -m eval.run_eval --mode all --index local` and commit the new baseline"
        )
        return problems
    for mode, base in baseline["overall"].items():
        cur = current["overall"].get(mode)
        if cur is None:
            problems.append(f"{mode}: missing from the current run")
            continue
        for metric in CHECKED:
            drop = base[metric] - cur[metric]
            if drop > tolerance:
                problems.append(
                    f"{mode} {metric}: {base[metric] * 100:.1f} -> {cur[metric] * 100:.1f} "
                    f"(-{drop * 100:.1f} points, allowed {tolerance * 100:.1f})"
                )
    return problems


def table(current: dict, baseline: dict) -> str:
    rows = [f"{'mode':14} " + " ".join(f"{m:>15}" for m in CHECKED)]
    for mode, base in baseline["overall"].items():
        cur = current["overall"].get(mode, {})
        cells = []
        for m in CHECKED:
            c = cur.get(m)
            cells.append(
                f"{base[m] * 100:5.1f} -> {c * 100:5.1f}" if c is not None else "missing".rjust(15)
            )
        rows.append(f"{mode:14} " + " ".join(f"{x:>15}" for x in cells))
    return "\n".join(rows)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Compare a retrieval eval summary to the baseline.")
    p.add_argument("current", type=Path, help="summary JSON from the new run")
    p.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    p.add_argument("--tolerance", type=float, default=TOLERANCE)
    args = p.parse_args(argv)

    current = json.loads(args.current.read_text())
    baseline = json.loads(args.baseline.read_text())
    print("baseline -> current (%)\n" + table(current, baseline) + "\n")
    problems = compare(current, baseline, args.tolerance)
    if problems:
        print("Retrieval regression:\n" + "\n".join(f"  - {x}" for x in problems))
        return 1
    print("No regression.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
