# Football RAG

A question-answering system about football (soccer) that uses **hybrid retrieval**: BM25 keyword search plus dense vectors, combined with RRF fusion in Qdrant, then a cross-encoder reranker. Claude writes the answer and cites its sources.

> Work in progress. Phase 1 is the IFAB Laws of the Game assistant.

## Run locally

```bash
cd backend
cp .env.example .env      # fill in your keys
uv sync
uv run uvicorn app.main:app --reload
# http://localhost:8000/health
```

## Tests and lint

```bash
cd backend
uv run pytest
uv run ruff check . && uv run ruff format --check .
```

## Status

- [x] Project skeleton, config, `/health`
- [ ] Qdrant, ingestion, hybrid retrieval, reranking
- [ ] `/ask` with citations
- [ ] Evaluation: `none | bm25 | dense | hybrid | hybrid_rerank`
- [ ] Frontend and deployment
