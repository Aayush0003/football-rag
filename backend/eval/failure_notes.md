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

---

# Eval set v1 (2026-12-25, `eval/results/rules_v1_retrieval.md`)

From here on, ranks are "first correct chunk" from the full eval (62 answerable questions,
Qdrant Cloud). 3 questions are missed by **every** mode, and 7 of the 12 everyday-wording
questions are missed by at least one of the hybrid modes.

## The Laws never use fan words

The words in these questions appear in **no** chunk of the Laws: "diving", "booked",
"back pass", "knock". "Keeper" only appears inside "goalkeeper".

| id | question | words the Laws use instead | best rank in any mode |
|---|---|---|---|
| v1-p04 | Do you get a yellow for diving? | "simulation", "feigning injury", "cautioned" | not in top 10 |
| v1-p09 | A fan runs on and touches the ball. What happens? | "outside agent" | not in top 10 |
| v1-p02 | Can the keeper pick up a back pass? | "deliberately kicked to the goalkeeper by a team-mate" | 4 (hybrid) |
| v1-p07 | Is the keeper allowed to come off their line before the pen is taken? | "defending goalkeeper must remain on the goal line" | 6 (hybrid) |

BM25 cannot match words that aren't there, and the small dense model only partly bridges
"diving" → "simulation". This is the clearest gap in the pipeline (everyday wording: Hit@5
58% for hybrid vs 100% on basic questions). Idea to test: rewrite the question into the
Laws' vocabulary with Haiku before searching, and measure it as a separate mode.

## The answer is one line inside a long list

**v1-e11** "Can a single moment of play earn a player two yellow cards?": missed by every
mode. The answer is the last sentence of `laws/law-12/4-disciplinary-action/2`, after two
lists of cautionable offences. The chunk's vector is about the lists, and "yellow cards"
pulls in the 2026/27 VAR chunks about "second yellow card" instead.

## The reranker sometimes makes it worse

| id | question | hybrid | hybrid_rerank |
|---|---|---|---|
| v1-p01 | Will I get booked for taking my shirt off after scoring? | 1 | 9 |
| v1-p02 | Can the keeper pick up a back pass? | 4 | 8 |
| v1-p03 | Is a professional foul … always a red card? | 10 | not in top 10 |

The reranker helps most on edge cases (Hit@5 80% → 93%) but hurts informal wording
(58% → 50%). The MiniLM cross-encoder was trained on web search questions and favours
chunks that repeat the question's words. Same ideas as above: a larger reranker, or blend
the reranker score with the hybrid rank.
