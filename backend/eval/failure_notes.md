# Failure notes

Questions the pipeline gets wrong, and why. Feeds the README's "Where it fails" section.
Ranks are "first chunk from the expected Law", from `scripts/compare_retrieval.py`
(14 sanity-check questions, not the eval set). Add the date and the commit when a case changes.

## Vocabulary mismatch: "yellow card" vs "cautioned" (2026-12-23)

**Question:** When does a reckless tackle get a yellow card?
**Expected:** Law 12 – 1. Direct free kick ("Reckless … must be cautioned").

| dense | bm25 | hybrid | hybrid_rerank |
|---|---|---|---|
| 7 | 2 | 6 | 2 |

The Laws say "cautioned", not "yellow card". The chunks that do say "yellow card" are the
2026/27 VAR change entries ("clearly incorrect second yellow card"), so dense and hybrid rank
those first. The cross-encoder reads question and chunk together and recovers it (#2).
Ideas: query rewriting with Haiku ("yellow card" → "caution"), or a small synonym list from
the Laws' glossary.

## Near-duplicate sentences: "kick-off" vs "goal kick" (2026-12-23)

**Question:** Can a goal be scored directly from the kick-off?
**Expected:** Law 8 – 1. Kick-off ("a goal may be scored directly against the opponents from
the kick-off").

| dense | bm25 | hybrid | hybrid_rerank |
|---|---|---|---|
| 2 | 3 | 2 | **7** |

Laws 13–17 each contain almost the same sentence ("A goal may be scored directly from a goal
kick / penalty kick / corner kick"). The small reranker (MiniLM-L-6) scores those higher and
pushes Law 8 from #2 to #7: it does not separate "kick-off" from "goal kick", and the answer
is one bullet deep inside a long chunk. Ideas: larger reranker (MiniLM-L-12), or blend the
reranker score with the hybrid rank instead of replacing it. Decide with the full eval.
