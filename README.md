# Football Rules RAG

Ask a question about the football (soccer) rules and get an answer that quotes the exact rule. The system
searches the **IFAB Laws of the Game 2026/27** with **hybrid retrieval** (BM25 keyword search + dense
embeddings, fused with RRF in Qdrant), reorders the results with a **cross-encoder reranker**, and has
**Claude** write an answer with citations to the retrieved text.

Built as a measured system rather than a demo: a 68-question hand-written benchmark compares every
retrieval mode, CI fails if retrieval quality drops, and the misses are written up below.

**Live demo:** coming soon (backend on Google Cloud Run, page on Netlify).

**Headline result** (62 answerable questions): hybrid search + reranking puts the right rule **first
74.2%** of the time vs **62.9%** for dense-only and **45.2%** for keyword-only; MRR 0.80 vs 0.73 and 0.57.

## How it works

```mermaid
flowchart LR
    Q["Question"] --> D["Dense search<br/>bge-small embeddings<br/>top 50"]
    Q --> B["BM25 keyword search<br/>top 50"]
    D --> F["RRF fusion in Qdrant<br/>top 30"]
    B --> F
    F --> R["Cross-encoder reranker<br/>MiniLM-L-6<br/>top 6"]
    R --> C["Claude Sonnet 5.5<br/>answer with citations"]
    C --> A["Answer + quoted rules<br/>+ scores in the UI"]
    C -.->|"passages don't answer it"| I["I don't know based on<br/>the Laws of the Game"]
```

- **Why both searches:** keyword search finds exact terms ("goal kick", "Law 12", "2026/27") but misses
  rephrasing; embeddings match meaning but blur near-identical rules. Fusing the two ranked lists with
  RRF beats either one alone (table below).
- **Why a reranker:** it reads the question and each candidate together, which helps most on tricky edge
  cases (Hit@5 80% → 93%). It costs ~340 ms per question on a CPU.
- **Why citations:** Claude already knows a lot of football, so a correct answer doesn't prove the
  search worked. Every claim in an answer points to a quoted passage the user can check.
- **Data:** 173 chunks, split by Law and section (not by character count), including the
  "Law changes 2026/27" chapter, which is newer than most models' training data.
- **Stack:** Python, FastAPI, Qdrant Cloud, FastEmbed (ONNX models on CPU), Claude API, React + Vite,
  GitHub Actions, Docker.

## Results

Retrieval on the 62 answerable questions of [eval set v1](backend/eval/datasets/rules_v1.jsonl)
(68 hand-written questions: basics, edge cases, everyday wording, the 2026/27 changes, multi-rule
questions, and 6 the Laws can't answer). Full report:
[rules_v1_retrieval.md](backend/eval/results/rules_v1_retrieval.md).

| mode | Hit@1 | Hit@5 | MRR | nDCG@10 | Right Law first | p50 latency |
|---|---|---|---|---|---|---|
| BM25 only | 45.2 | 72.6 | 57.0 | 58.2 | 53.2 | 70 ms |
| Dense only | 62.9 | 85.5 | 72.7 | 69.6 | 74.2 | 70 ms |
| Hybrid (RRF) | 72.6 | 87.1 | 79.5 | 76.6 | 74.2 | 70 ms |
| **Hybrid + rerank** | **74.2** | **88.7** | **80.1** | **77.4** | **85.5** | 412 ms |

Hit@k = a correct chunk is in the top k. Scores in %, MRR and nDCG ×100. Latency includes the round trip
to Qdrant Cloud.

**Hit@5 by question type:**

| type | questions | BM25 | Dense | Hybrid | Hybrid + rerank |
|---|---|---|---|---|---|
| Basic rules | 16 | 81.2 | 100 | 100 | 100 |
| Edge cases | 15 | 66.7 | 73.3 | 80.0 | **93.3** |
| Everyday wording | 12 | 33.3 | 58.3 | 58.3 | 50.0 |
| 2026/27 law changes | 15 | 93.3 | 100 | 100 | 100 |
| Multi-rule | 4 | 100 | 100 | 100 | 100 |

What this shows: hybrid + rerank wins overall, mostly on edge cases. Everyday wording is the weak spot
for every mode (see below). The corpus is small (173 chunks), so the gaps between modes are modest.

Not measured yet: answer quality (faithfulness, correctness, citation accuracy with a Claude Haiku judge)
and the "no retrieval" baseline, where Claude answers from memory. Both need API credits and are next.

## Where it fails

Real misses from the eval set ("rank" = position of the first correct chunk; "–" = not in the top 10).
Full notes: [failure_notes.md](backend/eval/failure_notes.md).

| question | best mode's rank | why it fails |
|---|---|---|
| Do you get a yellow for diving? | – (all modes) | The Laws say "simulation" and "cautioned"; "diving" appears in no chunk, so BM25 has nothing to match and the small embedding model doesn't bridge the gap. |
| A fan runs on and touches the ball. What happens? | – (all modes) | The Laws call this an "outside agent". Same vocabulary gap. |
| Can a single moment of play earn a player two yellow cards? | – (all modes) | The answer is the last sentence of a long Law 12 chunk, after two lists of offences. The chunk's vector is "about" the lists, and "yellow card" pulls in the 2026/27 VAR entries instead. |
| Can the keeper pick up a back pass? | 4 (hybrid) → 8 (reranked) | "Back pass" isn't in the Laws ("deliberately kicked to the goalkeeper by a team-mate"), and the reranker pushes the right chunk down. |
| Will I get booked for taking my shirt off after scoring? | 1 (hybrid) → 9 (reranked) | Hybrid gets it right; the reranker (trained on web search) prefers chunks that repeat the question's words. |
| Is a professional foul that stops a clear chance always a red card? | 1 (dense) → 10 (hybrid) → – (reranked) | The Laws say "denying an obvious goal-scoring opportunity", not "professional foul". Dense finds it; BM25 doesn't, which drags the fused rank down, and the reranker then drops it. |
| Is the keeper allowed to come off their line before the pen is taken? | 6 (hybrid) | Three fan words at once ("keeper", "pen", "off their line"); no mode puts the rule in the top 5. |

The pattern: **the system is strong on rules-book wording and weak on fan wording.** Ideas to test, each
as its own eval mode so the effect is measured: rewrite the question into the Laws' vocabulary with Claude
Haiku before searching; blend the reranker score with the hybrid rank instead of replacing it; try a
larger reranker.

## Build the data

```bash
cd backend
uv run python -m scripts.download_laws   # IFAB PDF → data/raw/ (not committed)
uv run python -m scripts.build_chunks    # → data/processed/rules_chunks.jsonl
uv run python -m scripts.build_index     # embed + upload to Qdrant (safe to re-run)
uv run python -m scripts.compare_retrieval  # quick dense / bm25 / hybrid / hybrid_rerank sanity check
uv run python -m scripts.measure_memory     # RAM and latency of the API process
```

## Evaluate

```bash
cd backend
uv run python -m eval.run_eval --mode all                 # retrieval eval on Qdrant Cloud
uv run python -m eval.run_eval --mode all --index local   # same, on an in-memory copy (no network)
```

CI (GitHub Actions) runs lint, tests and the local eval on every push, and fails if Hit@1, Hit@5 or MRR
drops more than 2 points below the committed baseline (`eval/check_regression.py`).
After an intended change, re-run the local eval and commit the new `*_local*` results with it.

Results go to `backend/eval/results/` (latest: [rules_v1_retrieval.md](backend/eval/results/rules_v1_retrieval.md)).
Questions: [eval/datasets/rules_v1.jsonl](backend/eval/datasets/rules_v1.jsonl); known failures: [eval/failure_notes.md](backend/eval/failure_notes.md).

## Run locally

```bash
cd backend
cp .env.example .env      # fill in your keys
uv sync
uv run uvicorn app.main:app --reload
# http://localhost:8000/docs   (try /ask and /debug/retrieve)
```

Then the web page, in a second terminal:

```bash
cd frontend
npm install
npm run dev               # http://localhost:5173 (talks to the backend at VITE_API_URL, default http://localhost:8000)
```

The page shows the answer with clickable `[n]` citations, the exact quoted rule text, and every retrieved
chunk with its scores (reranker score, rank before reranking, dense rank, BM25 rank). If Claude isn't set up
on the server, it still shows the retrieved rules. If the server is slow to reply (free hosting sleeps when
idle), it says so.

## Deploy

The backend runs as a Docker image (models included) on **Google Cloud Run**; the page is a static
site on **Netlify**. Cloud Run scales to zero, so an idle demo costs nothing, and its free monthly
allowance covers far more traffic than a portfolio demo gets.

- `backend/Dockerfile` builds the image; CI builds and starts it on every push.
- `deploy/gcp/setup.sh` sets up Google Cloud once (see [deploy/gcp/README.md](deploy/gcp/README.md)):
  secrets, least-privilege identities, keyless GitHub deploys, a one-instance cap, budget alerts and a
  kill switch that makes the API private if the monthly budget is reached.
- `.github/workflows/deploy-backend.yml` deploys after CI passes on `main`.
- `netlify.toml` builds `frontend/` with strict security headers. In Netlify, set `VITE_API_URL` to
  the Cloud Run URL; then set the GitHub variable `CORS_ORIGINS` to `["https://<site>.netlify.app"]`.

## Tests and lint

```bash
cd backend
uv run pytest
uv run ruff check . && uv run ruff format --check .

cd ../frontend
npm test                  # Vitest + Testing Library
npm run build             # type check + production build
```

## Status

- [x] Project skeleton, config, `/health`
- [x] Qdrant connection and collection (dense + BM25 vectors)
- [x] Laws of the Game 2026/27 extraction and structure-based chunking (Laws 1–17 + Law changes chapter, 173 chunks)
- [x] Indexing: 173 chunks with dense (bge-small) + BM25 vectors in Qdrant Cloud
- [x] Retriever with `none | dense | bm25 | hybrid` modes (hybrid = server-side RRF in Qdrant)
- [x] Cross-encoder reranking (`hybrid_rerank`); memory measured: ~540 MB peak with all three models (see `scripts/measure_memory.py`)
- [x] `/ask` (answer + Claude citations + chunks with scores), `/debug/retrieve`, no-retrieval baseline via `mode=none` — real-Claude check pending an API key
- [x] Eval set v1: 68 hand-written questions (incl. 15 on the 2026/27 changes and 6 the Laws can't answer)
- [x] Retrieval eval for `bm25 | dense | hybrid | hybrid_rerank`: Hit@k, Recall@5, MRR, nDCG@10, latency, by category
- [x] GitHub Actions CI: ruff + pytest + retrieval regression check
- [ ] Answer eval with the `none` baseline and a Haiku judge (needs an Anthropic key)
- [x] Frontend (React + Vite): answer, citations, sources with scores, IFAB attribution
- [x] Docker image (models baked in), checked in CI
- [x] Security: request limits, security headers, strict CORS, dependency scanning, least-privilege cloud setup
- [ ] Deployment (Google Cloud Run + Netlify)

## Data and licence

Rules text: IFAB Laws of the Game 2026/27, © The IFAB
([official documents](https://www.theifab.com/laws-of-the-game-documents/)). The PDF is downloaded by
`scripts/download_laws.py` and is not stored in this repo. Every chunk keeps its source URL and the page
shows the attribution. This is an unofficial project, not affiliated with IFAB.
