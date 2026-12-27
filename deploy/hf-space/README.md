---
title: Football Rules RAG API
emoji: ⚽
colorFrom: green
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
short_description: Hybrid-search RAG API for the IFAB Laws of the Game
---

# Football Rules RAG API

Backend for the Football Rules Assistant: hybrid search (BM25 + dense, RRF fusion) and a
cross-encoder reranker over the IFAB Laws of the Game 2026/27, with Claude writing cited answers.

This Space is deployed automatically from GitHub; edit the code there, not here:
https://github.com/Aayush0003/football-rag

Endpoints: `GET /health`, `POST /ask`, `GET /debug/retrieve`, interactive docs at `/docs`.

Rules text: IFAB Laws of the Game 2026/27, © The IFAB. Unofficial project, not affiliated with IFAB.
