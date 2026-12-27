import { afterEach, describe, expect, it, vi } from "vitest";
import { ApiError, ask, RETRY_EVERY_MS, SLOW_AFTER_MS, TIMEOUT_MS, warmUp } from "./api";
import { askResponse, jsonResponse, retrieveResponse } from "./fixtures";

afterEach(() => vi.useRealTimers());

describe("ask", () => {
  it("posts the question and mode to /ask", async () => {
    const fetchImpl = vi.fn().mockResolvedValue(jsonResponse(askResponse()));
    const r = await ask("How many substitutes?", "hybrid", { fetchImpl });
    expect(r.kind).toBe("answer");
    const [url, init] = fetchImpl.mock.calls[0];
    expect(url).toBe("http://localhost:8000/ask");
    expect(init.method).toBe("POST");
    expect(JSON.parse(init.body)).toEqual({ question: "How many substitutes?", mode: "hybrid" });
  });

  it("falls back to retrieval only when Claude is not configured (503)", async () => {
    const fetchImpl = vi
      .fn()
      .mockResolvedValueOnce(jsonResponse({ detail: "Claude is not configured: set ANTHROPIC_API_KEY" }, 503))
      .mockResolvedValueOnce(jsonResponse(retrieveResponse()));
    const r = await ask("How many substitutes?", "hybrid_rerank", { fetchImpl });
    expect(r.kind).toBe("retrieval_only");
    if (r.kind !== "retrieval_only") throw new Error("unreachable");
    expect(r.reason).toContain("not configured");
    expect(r.data.chunks).toHaveLength(2);
    const url = new URL(fetchImpl.mock.calls[1][0]);
    expect(url.pathname).toBe("/debug/retrieve");
    expect(url.searchParams.get("q")).toBe("How many substitutes?");
    expect(url.searchParams.get("mode")).toBe("hybrid_rerank");
  });

  it("does not fall back for mode none (there is nothing to retrieve)", async () => {
    const fetchImpl = vi.fn().mockResolvedValue(jsonResponse({ detail: "Claude is not configured" }, 503));
    await expect(ask("Offside?", "none", { fetchImpl })).rejects.toMatchObject({ status: 503 });
    expect(fetchImpl).toHaveBeenCalledTimes(1);
  });

  it("uses the server's error message", async () => {
    const fetchImpl = vi.fn().mockResolvedValue(jsonResponse({ detail: "Rate limited by the Claude API; try again shortly" }, 429));
    await expect(ask("Offside?", "hybrid", { fetchImpl })).rejects.toThrow("Rate limited");
  });

  it("reads FastAPI validation errors", async () => {
    const fetchImpl = vi.fn().mockResolvedValue(jsonResponse({ detail: [{ msg: "String should have at least 3 characters" }] }, 422));
    await expect(ask("ab", "hybrid", { fetchImpl })).rejects.toThrow("at least 3 characters");
  });

  it("keeps retrying while the host says the server is starting, then succeeds", async () => {
    vi.useFakeTimers();
    const fetchImpl = vi
      .fn()
      .mockRejectedValueOnce(new TypeError("Failed to fetch"))
      .mockResolvedValueOnce(new Response("<html>Starting…</html>", { status: 503 }))
      .mockResolvedValueOnce(jsonResponse(askResponse()));
    const onSlow = vi.fn();
    const pending = ask("Offside?", "hybrid", { fetchImpl, onSlow });
    await vi.advanceTimersByTimeAsync(RETRY_EVERY_MS * 2);
    const r = await pending;
    expect(r.kind).toBe("answer");
    expect(fetchImpl).toHaveBeenCalledTimes(3);
    expect(onSlow).toHaveBeenCalled();
  });

  it("a host error page (503 without our JSON) is not treated as 'Claude not configured'", async () => {
    vi.useFakeTimers();
    const fetchImpl = vi.fn().mockResolvedValue(new Response("<html>Starting…</html>", { status: 503 }));
    const pending = ask("Offside?", "hybrid", { fetchImpl }).catch((e) => e);
    await vi.advanceTimersByTimeAsync(TIMEOUT_MS);
    const err = await pending;
    expect(err).toBeInstanceOf(ApiError);
    expect(err.message).toMatch(/Could not reach the server/);
    expect(fetchImpl.mock.calls.every(([u]) => u.endsWith("/ask"))).toBe(true);
  });

  it("does not retry a real error from our app", async () => {
    const fetchImpl = vi.fn().mockResolvedValue(jsonResponse({ detail: "Claude API error (500)" }, 502));
    await expect(ask("Offside?", "hybrid", { fetchImpl })).rejects.toThrow("Claude API error (500)");
    expect(fetchImpl).toHaveBeenCalledTimes(1);
  });

  it("stops when the user asks something else (abort)", async () => {
    const controller = new AbortController();
    const fetchImpl = vi.fn(
      (_u: RequestInfo | URL, init?: RequestInit) =>
        new Promise<Response>((_, reject) => init?.signal?.addEventListener("abort", () => reject(init.signal?.reason))),
    );
    const pending = ask("Offside?", "hybrid", { fetchImpl, signal: controller.signal });
    controller.abort();
    await expect(pending).rejects.not.toBeInstanceOf(ApiError);
    expect(fetchImpl).toHaveBeenCalledTimes(1);
  });

  it("calls onSlow when the server takes a while, and not when it is quick", async () => {
    vi.useFakeTimers();
    let resolve!: (r: Response) => void;
    const fetchImpl = vi.fn(() => new Promise<Response>((r) => (resolve = r)));
    const onSlow = vi.fn();
    const pending = ask("Offside?", "hybrid", { fetchImpl, onSlow });
    vi.advanceTimersByTime(SLOW_AFTER_MS - 1);
    expect(onSlow).not.toHaveBeenCalled();
    vi.advanceTimersByTime(1);
    expect(onSlow).toHaveBeenCalledTimes(1);
    resolve(jsonResponse(askResponse()));
    await pending;

    const quick = vi.fn().mockResolvedValue(jsonResponse(askResponse()));
    const onSlow2 = vi.fn();
    await ask("Offside?", "hybrid", { fetchImpl: quick, onSlow: onSlow2 });
    vi.advanceTimersByTime(SLOW_AFTER_MS * 2);
    expect(onSlow2).not.toHaveBeenCalled();
  });
});

describe("warmUp", () => {
  it("pings /health and ignores failures", async () => {
    const fetchImpl = vi.fn().mockRejectedValue(new TypeError("Failed to fetch"));
    warmUp(fetchImpl);
    expect(fetchImpl).toHaveBeenCalledWith("http://localhost:8000/health");
    await Promise.resolve();
  });
});
