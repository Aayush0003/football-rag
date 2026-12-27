import { afterEach, describe, expect, it, vi } from "vitest";
import { ApiError, ask, SLOW_AFTER_MS } from "./api";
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

  it("explains a network failure in plain words", async () => {
    const fetchImpl = vi.fn().mockRejectedValue(new TypeError("Failed to fetch"));
    const err = await ask("Offside?", "hybrid", { fetchImpl }).catch((e) => e);
    expect(err).toBeInstanceOf(ApiError);
    expect(err.message).toMatch(/Could not reach the server/);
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
