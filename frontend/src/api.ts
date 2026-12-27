import type { AskResponse, Result, RetrievalMode, RetrieveResponse } from "./types";

export const API_URL = (import.meta.env.VITE_API_URL ?? "http://localhost:8000").replace(/\/+$/, "");

/** After this long with no reply, tell the user the free server is probably waking up. */
export const SLOW_AFTER_MS = 3000;
/** A sleeping server can take about a minute to start, so allow a bit more than that. */
export const TIMEOUT_MS = 90_000;
/** While the server is starting, try again this often. */
export const RETRY_EVERY_MS = 3000;

export class ApiError extends Error {
  constructor(
    message: string,
    readonly status: number,
    /** True when the message came from our backend (a JSON `detail`), not a proxy page. */
    readonly fromApp = false,
  ) {
    super(message);
  }
}

/** The server is not answering yet (asleep or starting); worth trying again. */
class NotReady extends Error {}

interface Options {
  onSlow?: () => void;
  signal?: AbortSignal;
  fetchImpl?: typeof fetch;
}

function wait(ms: number, signal: AbortSignal) {
  return new Promise<void>((resolve, reject) => {
    const t = setTimeout(resolve, ms);
    signal.addEventListener("abort", () => {
      clearTimeout(t);
      reject(signal.reason);
    });
  });
}

async function once<T>(url: string, init: RequestInit, signal: AbortSignal, fetchImpl: typeof fetch): Promise<T> {
  let res: Response;
  try {
    res = await fetchImpl(url, { ...init, signal });
  } catch (err) {
    if (signal.aborted) throw err;
    throw new NotReady(); // network error: server down, asleep, or blocked
  }
  if (res.ok) return (await res.json()) as T;

  let detail: string | null = null;
  try {
    const body = await res.json();
    if (typeof body.detail === "string") detail = body.detail;
    else if (Array.isArray(body.detail) && body.detail[0]?.msg) detail = body.detail[0].msg;
  } catch {
    // not JSON: an error page from the host, not from our app
  }
  if (detail === null && [502, 503, 504].includes(res.status)) throw new NotReady();
  throw new ApiError(detail ?? `Request failed (${res.status})`, res.status, detail !== null);
}

async function request<T>(path: string, init: RequestInit, opts: Options): Promise<T> {
  const fetchImpl = opts.fetchImpl ?? fetch;
  const timeout = AbortSignal.timeout(TIMEOUT_MS);
  const signal = opts.signal ? AbortSignal.any([opts.signal, timeout]) : timeout;
  const deadline = Date.now() + TIMEOUT_MS;
  for (;;) {
    try {
      return await once<T>(`${API_URL}${path}`, init, signal, fetchImpl);
    } catch (err) {
      if (timeout.aborted) throw new ApiError("The server took too long to reply. Try again in a minute.", 0);
      if (!(err instanceof NotReady)) throw err;
      if (Date.now() + RETRY_EVERY_MS >= deadline)
        throw new ApiError("Could not reach the server. Try again in a minute.", 0);
      opts.onSlow?.();
      await wait(RETRY_EVERY_MS, signal);
    }
  }
}

/** Starts waking a sleeping server as soon as the page opens. Errors are ignored. */
export function warmUp(fetchImpl: typeof fetch = fetch): void {
  fetchImpl(`${API_URL}/health`).catch(() => {});
}

export function retrieve(question: string, mode: RetrievalMode, opts: Options = {}) {
  const params = new URLSearchParams({ q: question, mode, k: "6" });
  return request<RetrieveResponse>(`/debug/retrieve?${params}`, { method: "GET" }, opts);
}

/**
 * Ask a question. If our backend says Claude is not set up (503 with a message), fall back to
 * retrieval only, so the page still shows which rules were found and their scores.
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
      if (err instanceof ApiError && err.status === 503 && err.fromApp && mode !== "none") {
        const data = await retrieve(question, mode, opts);
        return { kind: "retrieval_only", data, reason: err.message };
      }
      throw err;
    }
  } finally {
    clearTimeout(slowTimer);
  }
}
