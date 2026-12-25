# Eval datasets

`rules_v1.jsonl`: 68 Phase 1 rules questions (one JSON object per line).

| field | meaning |
|---|---|
| `id` | `v1-` + category letter + number |
| `question` | written by hand in our own words, not copied from the chunks (copying would favour BM25) |
| `expected_sources` | chunk ids that contain the answer. **Any** of them counts as relevant; the first is the best single match. Empty for unanswerable questions |
| `reference_answer` | short answer, checked against the chunk text |
| `category` | `basic`, `edge_case`, `paraphrase` (everyday words: "keeper", "booked", "pen"), `law_changes_2026`, `multi_source`, `unanswerable` |
| `phase` | roadmap phase (1) |
| `answerable` | `false` = the Laws don't cover it; the right answer is "I don't know based on the Laws of the Game." |

A source is listed only if the chunk itself states the answer, not just because it is on the same topic.
For a 2026/27 change, both the updated Laws chunk and the "Law changes" chapter chunk count.

`tests/test_eval_dataset.py` checks the format, the category balance, and that every chunk id
still exists after re-chunking (run `python -m scripts.build_chunks` first).
