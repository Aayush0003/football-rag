import { act, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import App from "./App";
import { askResponse, jsonResponse, retrieveResponse } from "./fixtures";

/** Fakes the server: /health always answers; other requests get `responses` in order. */
function stubFetch(...responses: (Response | Promise<Response>)[]) {
  const queue = [...responses];
  const all = vi.fn((url: string, _init?: RequestInit) => {
    if (url.endsWith("/health")) return Promise.resolve(jsonResponse({ status: "ok" }));
    const next = queue.shift();
    return next ? Promise.resolve(next) : Promise.reject(new Error("unexpected request"));
  });
  vi.stubGlobal("fetch", all);
  // the calls a test cares about: everything except the warm-up ping
  return { get mock() { return { calls: all.mock.calls.filter(([u]) => !u.endsWith("/health")) }; }, all };
}

afterEach(() => {
  vi.unstubAllGlobals();
  vi.useRealTimers();
});

async function askQuestion(text = "How many substitutes?") {
  const user = userEvent.setup();
  await user.type(screen.getByLabelText("Your question"), text);
  await user.click(screen.getByRole("button", { name: "Ask" }));
  return user;
}

describe("App", () => {
  it("shows the answer, citation buttons, quotes and sources with scores", async () => {
    stubFetch(jsonResponse(askResponse()));
    render(<App />);
    await askQuestion();

    const answer = await screen.findByRole("region", { name: "Answer" });
    expect(answer).toHaveTextContent("Each team may use up to five substitutes.");
    expect(within(answer).getByRole("button", { name: "Show source 1" })).toBeInTheDocument();
    expect(within(answer).getByText(/claude-sonnet-5-5/)).toHaveTextContent("rerank 340 ms");

    const citations = screen.getByRole("region", { name: "Citations" });
    expect(citations).toHaveTextContent("Up to five substitutes may be used.");
    expect(citations).toHaveTextContent("Law changes 2026/27, pp. 140–141");

    const sources = screen.getByRole("region", { name: /Retrieved sources/ });
    expect(sources).toHaveTextContent("rerank 7.25");
    expect(sources).toHaveTextContent("before rerank #3");
    expect(sources).toHaveTextContent("dense #2");
    expect(sources).toHaveTextContent("BM25 #1");
    expect(sources).toHaveTextContent("BM25 –"); // second chunk was not found by keywords

    expect(screen.getByText(/© The IFAB/)).toBeInTheDocument();
  });

  it("opens the matching source when a citation marker is clicked", async () => {
    stubFetch(jsonResponse(askResponse()));
    Element.prototype.scrollIntoView = vi.fn();
    render(<App />);
    const user = await askQuestion();

    const details = () => document.querySelectorAll<HTMLDetailsElement>(".sources details");
    await screen.findByRole("region", { name: "Answer" });
    expect([...details()].map((d) => d.open)).toEqual([false, false]);

    await user.click(screen.getByRole("button", { name: "Show source 2" }));
    expect([...details()].map((d) => d.open)).toEqual([false, true]);
  });

  it("sends the chosen retrieval mode", async () => {
    const fetchFn = stubFetch(jsonResponse(askResponse({ mode: "bm25" })));
    render(<App />);
    const user = userEvent.setup();
    await user.selectOptions(screen.getByRole("combobox"), "bm25");
    await askQuestion();
    await screen.findByRole("region", { name: "Answer" });
    expect(JSON.parse(String(fetchFn.mock.calls[0][1]?.body)).mode).toBe("bm25");
  });

  it("shows sources only, with a notice, when Claude is not configured", async () => {
    stubFetch(jsonResponse({ detail: "Claude is not configured: set ANTHROPIC_API_KEY" }, 503), jsonResponse(retrieveResponse()));
    render(<App />);
    await askQuestion();

    expect(await screen.findByText(/answer step is unavailable/)).toHaveTextContent("Claude is not configured");
    expect(screen.queryByRole("region", { name: "Answer" })).not.toBeInTheDocument();
    expect(screen.getByRole("region", { name: /Retrieved sources \(2\)/ })).toBeInTheDocument();
  });

  it("shows the server's error", async () => {
    stubFetch(jsonResponse({ detail: "Rate limited by the Claude API; try again shortly" }, 429));
    render(<App />);
    await askQuestion();
    expect(await screen.findByRole("alert")).toHaveTextContent("Rate limited");
  });

  it("rejects a too-short question without calling the server", async () => {
    const fetchFn = stubFetch();
    render(<App />);
    await askQuestion("hi");
    expect(screen.getByRole("alert")).toHaveTextContent("longer question");
    expect(fetchFn.mock.calls).toHaveLength(0);
  });

  it("an example chip asks that question", async () => {
    const fetchFn = stubFetch(jsonResponse(askResponse()));
    render(<App />);
    const user = userEvent.setup();
    await user.click(screen.getByRole("button", { name: /How wide and how high is a goal/ }));
    await screen.findByRole("region", { name: "Answer" });
    expect(JSON.parse(String(fetchFn.mock.calls[0][1]?.body)).question).toBe("How wide and how high is a goal?");
  });

  it("pings /health when the page opens, to wake a sleeping server", () => {
    const { all } = stubFetch();
    render(<App />);
    expect(all.mock.calls.map(([u]) => u)).toEqual(["http://localhost:8000/health"]);
  });

  it("tells the user the server is waking up when it is slow", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    let resolve!: (r: Response) => void;
    stubFetch(new Promise<Response>((r) => (resolve = r)));
    render(<App />);
    await askQuestion();
    expect(screen.getByText("Searching the Laws…")).toBeInTheDocument();

    act(() => vi.advanceTimersByTime(3000));
    expect(screen.getByText(/Waking up the server/)).toBeInTheDocument();

    await act(async () => resolve(jsonResponse(askResponse())));
    expect(await screen.findByRole("region", { name: "Answer" })).toBeInTheDocument();
    expect(screen.queryByText(/Waking up the server/)).not.toBeInTheDocument();
  });
});
