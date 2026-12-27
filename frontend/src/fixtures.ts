import type { AskResponse, Chunk, RetrieveResponse } from "./types";

export function chunk(overrides: Partial<Chunk> = {}): Chunk {
  return {
    chunk_id: "laws/law-3/2-number-of-substitutions/0",
    rank: 1,
    score: 0.91,
    title: "Law 3 – The Players: 2. Number of substitutions",
    law: 3,
    section: "2. Number of substitutions",
    chapter: "laws",
    page_start: 52,
    page_end: 52,
    url: "https://www.theifab.com/laws/latest/the-players/",
    text: "Law 3 – The Players: 2. Number of substitutions\nUp to five substitutes may be used.",
    dense_rank: 2,
    bm25_rank: 1,
    rerank_score: 7.25,
    first_stage_rank: 3,
    ...overrides,
  };
}

export const second = chunk({
  chunk_id: "law_changes/details-of-all-law-changes/law-3/1",
  rank: 2,
  title: "Law changes 2026/27: Law 3",
  chapter: "law_changes",
  page_start: 140,
  page_end: 141,
  text: "Law changes 2026/27: Law 3\nA substituted player must leave within 10 seconds.",
  dense_rank: 1,
  bm25_rank: null,
  rerank_score: 5.1,
  first_stage_rank: 1,
});

export function askResponse(overrides: Partial<AskResponse> = {}): AskResponse {
  return {
    question: "How many substitutes?",
    answer: "Each team may use up to five substitutes.[1] Leave within 10 seconds.[2]",
    mode: "hybrid_rerank",
    grounded: true,
    idk: false,
    refused: false,
    truncated: false,
    citations: [
      { n: 1, chunk_id: chunk().chunk_id, title: chunk().title, law: 3, section: "2", page_start: 52, page_end: 52, url: chunk().url, quotes: ["Up to five substitutes may be used."] },
      { n: 2, chunk_id: second.chunk_id, title: second.title, law: 3, section: null, page_start: 140, page_end: 141, url: second.url, quotes: ["must leave within 10 seconds"] },
    ],
    chunks: [chunk(), second],
    model: "claude-sonnet-5-5",
    prompt_version: "answer_v1",
    timings_ms: { retrieve_ms: 70, rerank_ms: 340, llm_ms: 2100, total_ms: 2510 },
    usage: { input_tokens: 2000, output_tokens: 80 },
    attribution: "Rules text: IFAB",
    ...overrides,
  };
}

export function retrieveResponse(): RetrieveResponse {
  return { query: "How many substitutes?", mode: "hybrid_rerank", latency_ms: 412, extra: {}, chunks: [chunk(), second] };
}

export function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });
}
