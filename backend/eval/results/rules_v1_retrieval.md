# Retrieval eval: rules_v1

Run 2026-12-25 14:12 · commit `259b4a9` · dataset hash `575c1177` · index `cloud` · 62 answerable questions (6 unanswerable ones are scored in the answer eval)

Settings: dense `BAAI/bge-small-en-v1.5`, sparse `Qdrant/bm25`, reranker `Xenova/ms-marco-MiniLM-L-6-v2`; prefetch 50 per method, RRF k=60, rerank candidates 30.

## Overall

Hit@k = a correct chunk is in the top k. Recall@5 = share of all correct chunks in the top 5. Law@1 = the top chunk is at least from the right Law. Scores in %, MRR and nDCG ×100. Retrieval runs on local models and free-tier Qdrant, so it costs $0 per query; answer cost is measured in the answer eval.

| mode | Hit@1 | Hit@3 | Hit@5 | Hit@10 | Recall@5 | MRR | nDCG@10 | Law@1 | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|---|---|---|
| bm25 | 45.2 | 67.7 | 72.6 | 83.9 | 59.5 | 57.0 | 58.2 | 53.2 | 70 | 71 |
| dense | 62.9 | 80.6 | 85.5 | 90.3 | 71.4 | 72.7 | 69.6 | 74.2 | 70 | 80 |
| hybrid | 72.6 | 83.9 | 87.1 | 95.2 | 73.5 | 79.5 | 76.6 | 74.2 | 70 | 80 |
| hybrid_rerank | 74.2 | 83.9 | 88.7 | 93.5 | 76.0 | 80.1 | 77.4 | 85.5 | 412 | 465 |

## Hit@5 by category

| category | n | bm25 | dense | hybrid | hybrid_rerank |
|---|---|---|---|---|---|
| basic | 16 | 81.2 | 100.0 | 100.0 | 100.0 |
| edge_case | 15 | 66.7 | 73.3 | 80.0 | 93.3 |
| paraphrase | 12 | 33.3 | 58.3 | 58.3 | 50.0 |
| law_changes_2026 | 15 | 93.3 | 100.0 | 100.0 | 100.0 |
| multi_source | 4 | 100.0 | 100.0 | 100.0 | 100.0 |

## MRR by category

| category | bm25 | dense | hybrid | hybrid_rerank |
|---|---|---|---|---|
| basic | 58.8 | 89.1 | 95.8 | 92.2 |
| edge_case | 48.7 | 59.9 | 73.1 | 79.1 |
| paraphrase | 32.0 | 43.3 | 51.3 | 42.1 |
| law_changes_2026 | 81.9 | 92.2 | 88.9 | 96.7 |
| multi_source | 63.3 | 70.8 | 87.5 | 87.5 |

## Questions missed (no correct chunk in the top 5)

Rank = position of the first correct chunk in the top 10 (– = not found). Rows are questions missed by at least one mode.

| id | question | bm25 | dense | hybrid | hybrid_rerank |
|---|---|---|---|---|---|
| v1-b01 | How long does a football match last? | **6** | 1 | 1 | 1 |
| v1-b07 | When does a goal count? | **8** | 1 | 1 | 1 |
| v1-b13 | When is a goal kick given? | **–** | 2 | 1 | 1 |
| v1-e03 | A substitute of the attacking team comes on without permission, interferes, and their team scores. The referee notices before the restart. What is the decision? | **7** | 5 | 2 | 3 |
| v1-e04 | What happens if the ball bursts during a penalty kick while it is travelling towards goal? | **–** | **9** | **8** | 1 |
| v1-e05 | Does the ball need to leave the penalty area at a goal kick before it is in play? | **–** | **6** | **7** | 1 |
| v1-e06 | If the ball hits an attacker's arm by accident and goes straight into the goal, does the goal stand? | 1 | **6** | 1 | 1 |
| v1-e11 | Can a single moment of play earn a player two yellow cards? | **–** | **–** | **–** | **–** |
| v1-e15 | Can the VAR still review an incident after play has restarted? | **–** | 1 | 5 | 1 |
| v1-p01 | Will I get booked for taking my shirt off after scoring? | 1 | **–** | 1 | **9** |
| v1-p02 | Can the keeper pick up a back pass? | **–** | **–** | 4 | **8** |
| v1-p03 | Is a professional foul that stops a clear chance to score always a red card? | **–** | 1 | **10** | **–** |
| v1-p04 | Do you get a yellow for diving? | **–** | **–** | **–** | **–** |
| v1-p07 | Is the keeper allowed to come off their line before the pen is taken? | **8** | **–** | **6** | **9** |
| v1-p08 | Can you score straight from kick-off? | **10** | 2 | 2 | 1 |
| v1-p09 | A fan runs on and touches the ball. What happens? | **–** | **–** | **–** | **–** |
| v1-p10 | Does the ref have to stop the game if a player has only taken a small knock? | **–** | 2 | **7** | 2 |
| v1-p12 | How long is the keeper allowed to hold onto the ball? | **9** | 1 | 1 | 1 |
| v1-c06 | What is the punishment for stalling over a goal kick under the new Laws? | **9** | 1 | 3 | 2 |
