// Mirrors backend/app/schemas.py. Keep the two in step.

export type RetrievalMode = "none" | "bm25" | "dense" | "hybrid" | "hybrid_rerank";

export interface Chunk {
  chunk_id: string;
  rank: number;
  score: number;
  title: string;
  law: number | null;
  section: string | null;
  chapter: string;
  page_start: number;
  page_end: number;
  url: string;
  text: string;
  dense_rank: number | null;
  bm25_rank: number | null;
  rerank_score: number | null;
  first_stage_rank: number | null;
}

export interface Citation {
  n: number;
  chunk_id: string;
  title: string;
  law: number | null;
  section: string | null;
  page_start: number;
  page_end: number;
  url: string;
  quotes: string[];
}

export interface AskResponse {
  question: string;
  answer: string;
  mode: string;
  grounded: boolean;
  idk: boolean;
  refused: boolean;
  truncated: boolean;
  citations: Citation[];
  chunks: Chunk[];
  model: string | null;
  prompt_version: string;
  timings_ms: Record<string, number>;
  usage: Record<string, number | boolean>;
  attribution: string;
}

export interface RetrieveResponse {
  query: string;
  mode: string;
  latency_ms: number;
  extra: Record<string, number>;
  chunks: Chunk[];
}

/** What the page shows: a full answer, or sources only when Claude is unavailable. */
export type Result =
  | { kind: "answer"; data: AskResponse }
  | { kind: "retrieval_only"; data: RetrieveResponse; reason: string };
