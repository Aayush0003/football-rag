# Football RAG — Project Memory

Personal portfolio project: a **hybrid-search RAG system about football (soccer)**.
It answers questions about the rules, matches and players, and later tactics, with cited sources.
The goal is a resume-quality project, so **measurable retrieval quality matters more than features**.

---

## Why this project exists (keep this in mind when making choices)

- Basic "chat with your PDFs" RAG is common and does not stand out. This project stands out by:
  1. **Hybrid retrieval** (BM25 + dense vectors) with **reranking**, and a clear reason for each part.
  2. An **evaluation harness** with real numbers comparing baselines.
  3. Handling **unstructured text and structured data** through query routing.
- Soccer suits hybrid search: BM25 is good at exact names, accented spellings (Ødegaard, Müller), competitions, years and stats. Dense vectors are good at conceptual questions ("teams that press high", "what counts as handball?").
- **Known trap:** LLMs already know a lot about soccer. A correct answer does not prove retrieval works. So:
  - every answer must cite retrieved chunks
  - the eval always includes a **"no retrieval" baseline** that the pipeline must beat
  - prefer niche or recent data where retrieval clearly matters (e.g. the "Law changes 2026/27" chapter, per-match stats)
- **Expect small gains on a small corpus.** The Laws are only a few hundred chunks, so dense-only may already do well and hybrid may win by only a little in Phase 1. Report the real numbers either way. The bigger hybrid win is expected in Phase 2 (exact player names, accents, stats), so don't over-polish Phase 1.

---

## Tech stack (decided)

| Layer | Choice | Notes |
|---|---|---|
| Backend | **Python + FastAPI** | One API service. Keep endpoints thin; logic lives in `app/` modules. |
| Vector store | **Qdrant** (Qdrant Cloud free tier; local Docker for dev) | Chosen over Chroma because Qdrant does **dense + sparse (BM25) hybrid search with server-side RRF fusion** in one query (Query API with `prefetch` + `fusion: rrf`). Chroma would need a separate BM25 library and manual fusion. Free cloud cluster: 1 GB RAM, 0.5 vCPU, 4 GB disk, no credit card. It can pause after inactivity, so reactivate it from the Qdrant console if needed. |
| Dense embeddings | Small open model via **FastEmbed** (e.g. `BAAI/bge-small-en-v1.5`), or Qdrant Cloud Inference free models | Claude has no embedding API. Keep the embedding model configurable. |
| Sparse / BM25 | Qdrant sparse vectors with the `Qdrant/bm25` model (FastEmbed) | Stored in the same collection as the dense vectors (named vectors). |
| Reranker | Cross-encoder. Start with a small ONNX model via FastEmbed `TextCrossEncoder` (e.g. `Xenova/ms-marco-MiniLM-L-6-v2`). Fall back to a hosted rerank API if memory is too tight on the free host. | Rerank the top 20–50 fused results down to the top 5–8. Put it behind a `Reranker` interface so it can be swapped. |
| LLM (answers) | **Claude Sonnet 5.5** (`claude-sonnet-5-5`) | Grounded answer generation with citations. |
| LLM (cheap tasks) | **Claude Haiku 5.5** (`claude-haiku-5-5`) | Query routing, query rewriting, LLM-as-judge in evals. Keep model names in config, not hardcoded. |
| Structured stats (Phase 2+) | **DuckDB** file built from StatsBomb Open Data | Read-only, so it can ship inside the Docker image. |
| Frontend | Small **React + Vite** app (or plain HTML/JS) | Shows the answer, citations, retrieved chunks and their scores. |
| Deploy: frontend | **Netlify** (static site, free) | Netlify hosts static sites and functions. It will not run the FastAPI + model backend. |
| Deploy: backend | **Render free web service** (Docker) | Free tier: 512 MB RAM, spins down after 15 min idle, about 1 min cold start, ephemeral filesystem. The UI should show a "waking up the server…" message. If 512 MB is too small for the reranker, use a hosted rerank API or a smaller model. |
| Eval | Custom harness + RAGAS-style metrics, LLM judge = Haiku | See the Evaluation section. |
| Observability | Log per query: retrieved ids, scores, route, latency, token usage. Optional: Langfuse. | |

Secrets (`ANTHROPIC_API_KEY`, `QDRANT_URL`, `QDRANT_API_KEY`, etc.) go in `.env`, which is never committed. Provide `.env.example`.

---

## Architecture

```
            ┌──────────────┐
 question → │ Query router │  (Haiku; Phase 2+)
            └──────┬───────┘
     ┌─────────────┼──────────────────┐
     ▼             ▼                  ▼
  rules/text    stats tool         tactics tool (Phase 3)
  retrieval     (DuckDB SQL)       (computed metrics + concept retrieval)
     │
     ▼
 Qdrant hybrid query:
   prefetch dense (top 50) + prefetch sparse/BM25 (top 50)
   → RRF fusion → top ~30
     │
     ▼
 Cross-encoder rerank → top 5–8 chunks
     │
     ▼
 Claude Sonnet: answer with [citations]; say "I don't know" if evidence is weak
```

Design rules:
- **Every chunk has a `source_type`** payload field from day one: `rules | match | player | team | tactics`. Also keep `source`, `title`, `section`, `url`, `license`, `chunk_id`. Rules chunks also carry `chapter` (`laws | law_changes`, later `var`), `law` (number, if any) and `page`.
- **Retrieval sits behind one interface** (`Retriever.search(query, filters) -> list[Hit]`), so new indexes and tools plug in without rewriting the pipeline.
- Retrieval modes must be switchable by config for the eval: `none | bm25 | dense | hybrid | hybrid_rerank`.
- Chunk by document structure (law, section, paragraph), not a fixed character count. Use a small overlap.

### Suggested repo layout
```
backend/
  app/
    main.py            # FastAPI app & routes (/ask, /health, /debug/retrieve)
    config.py          # settings via pydantic-settings
    ingest/            # loaders, cleaners, chunkers per source
    retrieval/         # qdrant client, hybrid search, reranker
    routing/           # query router (Phase 2)
    tools/             # stats (DuckDB), tactics metrics (Phase 3)
    generation/        # prompts, Claude client, citation formatting
  eval/
    datasets/          # versioned question sets (jsonl)
    run_eval.py        # runs all retrieval modes, writes results table
    results/           # committed CSV/markdown results per run
  scripts/             # build_index.py, build_duckdb.py
  tests/
  Dockerfile
frontend/              # React + Vite, deployed to Netlify
README.md              # architecture diagram, eval results table, demo link
```

---

## Roadmap

### Phase 1: Rules assistant (MVP), about 3–4 weeks
Goal: answer rules questions accurately, citing the exact Law.
- [x] Ingest the **IFAB Laws of the Game** PDF (2026/27, English, single pages; downloaded by `scripts/download_laws.py`, not committed). Extract Laws 1–17 by font/size structure.
- [x] Chunk by Law and section, with metadata like `Law 12 – Fouls and Misconduct`. Also index the **"Law changes 2026/27"** chapter (`chapter = "law_changes"`), since it is where Claude's memory is most likely out of date. The VAR protocol chapter comes later.
- [ ] Qdrant collection with named dense and sparse (BM25) vectors, plus a hybrid query with RRF.
- [ ] Cross-encoder reranker.
- [ ] `/ask` endpoint: answer + citations + retrieved chunks with scores. Refuse when evidence is weak.
- [ ] Eval set v1: **50–75 rules questions** with expected Law and section, including tricky edge cases and **10–15 questions on the 2026/27 Law changes**. Questions are written or checked by hand (not generated from the chunks, which would inflate BM25 scores).
- [ ] Eval comparing `none | bm25 | dense | hybrid | hybrid_rerank`, written to a results table with latency and cost per mode.
- [ ] **GitHub Actions CI:** ruff + pytest + a small retrieval regression check that fails if Recall@k drops below the last committed result.
- [ ] Frontend: question box, answer, expandable sources with scores.
- [ ] Docker, deploy (Render + Netlify), README with diagram, results table and a **"Where it fails"** section (5–10 wrong answers and why).
- [ ] Short public write-up (blog or LinkedIn post) of what was measured and learned.
- **Done when:** a public demo works, the README shows the eval table, and the hybrid+rerank setup beats the baselines.
- **Ship publicly before starting Phase 2.**

### Phase 2: Match and competition data, about 3–4 weeks
Goal: factual questions about players, teams and matches.
- [ ] **StatsBomb Open Data** for one competition (one World Cup or Euros). Build `stats.duckdb`.
- [ ] Wikipedia pages for that competition's teams and players (CC BY-SA, so attribute them) into Qdrant with `source_type` = `team`/`player`.
- [ ] **Query router** (Haiku): `rules` → rules index; narrative facts → text retrieval; numeric stats → DuckDB SQL tool.
- [ ] Name and alias handling ("Leo Messi" / "Lionel Messi" / "Messi"), including accent folding.
- [ ] Eval set v2: +50 questions. Measure **routing accuracy** and **answer accuracy** separately.

### Phase 3: Tactics explainer (optional), 4+ weeks
Only start this if Phases 1 and 2 are finished well, with numbers. Two finished phases beat three half-finished ones.
Goal: explain how and why a team played the way it did, grounded in data.
- [ ] Compute metrics from event data: PPDA (pressing intensity), regains by zone, pass networks, average positions and implied formation.
- [ ] Small tactics-concepts corpus (self-written or openly licensed): low block, gegenpressing, inverted full-back, and so on.
- [ ] Tool-calling flow: Claude calls metric tools and retrieves concepts, then explains with numbers and citations.
- [ ] Rubric eval: is every claim backed by a computed number or a retrieved source, and is the concept applied correctly? LLM judge plus manual spot checks.
- [ ] Optional: pass-network and pressing heatmap visuals with `mplsoccer`.

---

## Evaluation (what matters most)

- Question sets live in `eval/datasets/*.jsonl` and are **versioned** (v1, v2, …). Fields: `id, question, expected_sources (chunk ids or Law/section), reference_answer, category, phase`.
- Retrieval metrics: **Recall@k, MRR, nDCG@k**.
- Answer metrics: **faithfulness** (claims supported by retrieved context), **answer correctness**, citation accuracy. Judge = Haiku with a fixed rubric prompt.
- Always compare: `none` (LLM only), `bm25`, `dense`, `hybrid`, `hybrid_rerank`. Also report latency and cost per query.
- Re-run the eval after every meaningful change and commit the results. A chart of scores across phases goes in the README.
- Report results **by category** too (e.g. basic rules vs. 2026/27 changes), so the gap over the no-retrieval baseline is visible where it matters.
- Keep a list of failed questions with a short reason for each; it feeds the README's "Where it fails" section.

---

## Data and licensing rules

- OK: IFAB Laws of the Game (official public document, attribute IFAB), StatsBomb Open Data (follow its attribution terms), Wikipedia (CC BY-SA, attribute it).
- **Do not** scrape news sites, FBref, Transfermarkt or similar without checking their terms. This is a public portfolio project.
- Store `license` and `url` on every chunk, and show the attribution in the UI.

---

## Conventions

- Python 3.11+, type hints, `ruff` for lint and format, `pytest` for tests.
- Config through environment and `pydantic-settings`. No hardcoded model names, keys or URLs.
- Small, reviewable commits. Keep the eval runnable with one command (`python -m eval.run_eval --mode all`).
- Prompts live in files under `generation/prompts/`, versioned like code.

## Resume bullet target (fill in real numbers)
> Built a hybrid-retrieval RAG system for football (BM25 + dense embeddings with RRF fusion and cross-encoder reranking, Qdrant, FastAPI, Claude); improved Recall@5 from X to Y over a vector-only baseline on a Z-question benchmark; added query routing to SQL over match event data.
