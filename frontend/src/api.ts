import type { AskResponse, Result, RetrievalMode, RetrieveResponse } from "./types";

export const API_URL = (import.meta.env.VITE_API_URL ?? "http://localhost:8000").replace(/\/+$/, "");

/** After this long with no reply, tell the user the free server is probably waking up. */
export const SLOW_AFTER_MS = 3000;
/** Render's free tier takes about a minute to wake, so allow a bit more than that. */
export const TIMEOUT_MS = 90_000;

export class ApiError extends Error {
  constructor(
    message: string,
    readonly status: number,
  ) {
    super(message);
  }
}

interface Options {
  onSlow?: () => void;
  signal?: AbortSignal;
  fetchImpl?: typeof fetch;
}

async function request<T>(path: string, init: RequestInit, opts: Options): Promise<T> {
  const fetchImpl = opts.fetchImpl ?? fetch;
  const timeout = AbortSignal.timeout(TIMEOUT_MS);
  const signal = opts.signal ? AbortSignal.any([opts.signal, timeout]) : timeout;
  let res: Response;
  try {
    res = await fetchImpl(`${API_URL}${path}`, { ...init, signal });
  } catch (err) {
    if (timeout.aborted) throw new ApiError("The server took too long to reply. Try again.", 0);
    if (opts.signal?.aborted) throw err;
    throw new ApiError("Could not reach the server. Is the backend running?", 0);
  }
  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      const body = await res.json();
      if (typeof body.detail === "string") detail = body.detail;
      else if (Array.isArray(body.detail) && body.detail[0]?.msg) detail = body.detail[0].msg;
    } catch {
      // body was not JSON; keep the generic message
    }
    throw new ApiError(detail, res.status);
  }
  return (await res.json()) as T;
}

export function retrieve(question: string, mode: RetrievalMode, opts: Options = {}) {
  const params = new URLSearchParams({ q: question, mode, k: "6" });
  return request<RetrieveResponse>(`/debug/retrieve?${params}`, { method: "GET" }, opts);
}

/**
 * Ask a question. If Claude is not set up on the server (503), fall back to retrieval only,
 * so the page still shows which rules were found and their scores.
 */
export async function ask(question: string, mode: RetrievalMode, opts: Options = {}): Promise<Result> {
  const slowTimer = setTimeout(() => opts.onSlow?.(), SLOW_AFTER_MS);
  try {
    try {
      const data = await request<AskResponse>(
        "/ask",
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ question, mode }),
        },
        opts,
      );
      return { kind: "answer", data };
    } catch (err) {
      if (err instanceof ApiError && err.status === 503 && mode !== "none") {
        const data = await retrieve(question, mode, opts);
        return { kind: "retrieval_only", data, reason: err.message };
      }
      throw err;
    }
  } finally {
    clearTimeout(slowTimer);
  }
}
