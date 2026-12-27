# Football RAG

A question-answering system about football (soccer) that uses **hybrid retrieval**: BM25 keyword search plus dense vectors, combined with RRF fusion in Qdrant, then a cross-encoder reranker. Claude writes the answer and cites its sources.

> Work in progress. Phase 1 is the IFAB Laws of the Game assistant.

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

The backend runs as a Docker image (models included) on a free **Hugging Face Space**; the page is a static
site on **Netlify**. Render's free tier was the first plan, but its 512 MB is below what the app needs
(~390 MB at rest, ~540 MB while reranking).

- `backend/Dockerfile` builds the image. CI builds it and starts it on every push.
- `.github/workflows/deploy-backend.yml` copies the backend to the Space after CI passes on `main`.
  It needs the repo secret `HF_TOKEN` (a Hugging Face token with write access) and the repo variable
  `HF_SPACE` (e.g. `your-name/football-rag-api`); until both exist it skips.
- In the Space settings, add the secrets `QDRANT_URL`, `QDRANT_API_KEY` (and `ANTHROPIC_API_KEY` for
  written answers), and the variable `CORS_ORIGINS` = `["https://<your-site>.netlify.app"]`.
- `netlify.toml` builds `frontend/`. In Netlify, set `VITE_API_URL` = `https://<user>-<space>.hf.space`.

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
- [ ] Deployment (Hugging Face Space + Netlify)
