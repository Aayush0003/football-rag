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

## Run locally

```bash
cd backend
cp .env.example .env      # fill in your keys
uv sync
uv run uvicorn app.main:app --reload
# http://localhost:8000/docs   (try /ask and /debug/retrieve)
```

## Tests and lint

```bash
cd backend
uv run pytest
uv run ruff check . && uv run ruff format --check .
```

## Status

- [x] Project skeleton, config, `/health`
- [x] Qdrant connection and collection (dense + BM25 vectors)
- [x] Laws of the Game 2026/27 extraction and structure-based chunking (Laws 1–17 + Law changes chapter, 173 chunks)
- [x] Indexing: 173 chunks with dense (bge-small) + BM25 vectors in Qdrant Cloud
- [x] Retriever with `none | dense | bm25 | hybrid` modes (hybrid = server-side RRF in Qdrant)
- [x] Cross-encoder reranking (`hybrid_rerank`); memory measured: ~540 MB peak with all three models (see `scripts/measure_memory.py`)
- [x] `/ask` (answer + Claude citations + chunks with scores), `/debug/retrieve`, no-retrieval baseline via `mode=none` — real-Claude check pending an API key
- [ ] Evaluation: `none | bm25 | dense | hybrid | hybrid_rerank`
- [ ] Frontend and deployment
