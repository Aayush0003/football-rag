import { useEffect, useMemo, useRef, useState } from "react";
import { ApiError, ask, warmUp } from "./api";
import { AnswerText } from "./components/AnswerText";
import { Citations } from "./components/Citations";
import { ms } from "./components/format";
import { Sources } from "./components/Sources";
import type { Result, RetrievalMode } from "./types";

export const MODES: { value: RetrievalMode; label: string }[] = [
  { value: "hybrid_rerank", label: "Hybrid + rerank (best)" },
  { value: "hybrid", label: "Hybrid (BM25 + dense)" },
  { value: "dense", label: "Dense only" },
  { value: "bm25", label: "BM25 only" },
  { value: "none", label: "No retrieval (Claude alone)" },
];

export const EXAMPLES = [
  "How quickly does a player being substituted have to leave the pitch under the 2026/27 Laws?",
  "Can a player be penalised for offside if they get the ball straight from a throw-in?",
  "What can the referee do if a team is wasting time before taking a throw-in?",
  "How wide and how high is a goal?",
];

const ATTRIBUTION = "Rules text: IFAB Laws of the Game 2026/27, © The IFAB.";

type Status = "idle" | "loading" | "slow";

export default function App() {
  const [question, setQuestion] = useState("");
  const [mode, setMode] = useState<RetrievalMode>("hybrid_rerank");
  const [status, setStatus] = useState<Status>("idle");
  const [result, setResult] = useState<Result | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [openId, setOpenId] = useState<string | null>(null);
  const inFlight = useRef<AbortController | null>(null);

  useEffect(() => warmUp(), []);

  async function submit(q: string) {
    const text = q.trim();
    if (text.length < 3) {
      setError("Please type a longer question.");
      return;
    }
    inFlight.current?.abort();
    const controller = new AbortController();
    inFlight.current = controller;
    setStatus("loading");
    setError(null);
    setResult(null);
    setOpenId(null);
    try {
      const r = await ask(text, mode, { signal: controller.signal, onSlow: () => setStatus("slow") });
      if (controller.signal.aborted) return;
      setResult(r);
    } catch (err) {
      if (controller.signal.aborted) return;
      setError(err instanceof ApiError ? err.message : "Something went wrong. Try again.");
    } finally {
      if (inFlight.current === controller) {
        inFlight.current = null;
        setStatus("idle");
      }
    }
  }

  const chunks = result?.data.chunks ?? [];
  const answer = result?.kind === "answer" ? result.data : null;
  const citedAs = useMemo(
    () => new Map((answer?.citations ?? []).map((c) => [c.chunk_id, c.n] as const)),
    [answer],
  );
  const known = useMemo(() => new Set((answer?.citations ?? []).map((c) => c.n)), [answer]);

  function openSource(chunkId: string) {
    setOpenId(chunkId);
    // wait for the <details> to open, then bring it into view
    requestAnimationFrame(() =>
      document.getElementById(`src-${chunkId}`)?.scrollIntoView({ behavior: "smooth", block: "center" }),
    );
  }

  const busy = status !== "idle";

  return (
    <div className="page">
      <header>
        <h1>Football Rules Assistant</h1>
        <p className="muted">
          Ask about the IFAB Laws of the Game 2026/27. Answers cite the exact rule text, found by hybrid search
          (keywords + meaning) and a reranker.
        </p>
      </header>

      <form
        className="ask"
        onSubmit={(e) => {
          e.preventDefault();
          void submit(question);
        }}
      >
        <label htmlFor="question" className="sr-only">
          Your question
        </label>
        <textarea
          id="question"
          value={question}
          maxLength={500}
          rows={2}
          placeholder="e.g. Can a goalkeeper score directly from a goal kick?"
          onChange={(e) => setQuestion(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !e.shiftKey) {
              e.preventDefault();
              void submit(question);
            }
          }}
        />
        <div className="controls">
          <label>
            Retrieval{" "}
            <select value={mode} onChange={(e) => setMode(e.target.value as RetrievalMode)}>
              {MODES.map((m) => (
                <option key={m.value} value={m.value}>
                  {m.label}
                </option>
              ))}
            </select>
          </label>
          <button type="submit" disabled={busy}>
            {busy ? "Searching…" : "Ask"}
          </button>
        </div>
      </form>

      <div className="examples">
        <span className="muted">Try:</span>
        {EXAMPLES.map((ex) => (
          <button
            key={ex}
            type="button"
            className="chip"
            disabled={busy}
            onClick={() => {
              setQuestion(ex);
              void submit(ex);
            }}
          >
            {ex}
          </button>
        ))}
      </div>

      <div aria-live="polite">
        {status === "loading" && <p className="status">Searching the Laws…</p>}
        {status === "slow" && (
          <p className="status">
            Waking up the server… The free host sleeps after 15 minutes without visitors, so the first question can
            take up to a minute.
          </p>
        )}
        {error && (
          <p className="error" role="alert">
            {error}
          </p>
        )}
      </div>

      {result?.kind === "retrieval_only" && (
        <p className="notice">
          The answer step is unavailable right now ({result.reason}). Showing the rules the search found.
        </p>
      )}

      {answer && (
        <section aria-labelledby="answer-heading" className="answer">
          <h2 id="answer-heading">Answer</h2>
          <AnswerText
            text={answer.answer}
            known={known}
            onCite={(n) => {
              const c = answer.citations.find((x) => x.n === n);
              if (c) openSource(c.chunk_id);
            }}
          />
          {answer.idk && <p className="muted">The retrieved rules did not contain enough evidence to answer.</p>}
          {answer.truncated && <p className="muted">The answer was cut short.</p>}
          {answer.mode === "none" && (
            <p className="muted">No retrieval: this answer is from Claude's own memory and has no citations.</p>
          )}
          <p className="meta muted">
            {answer.model ?? "model n/a"} · search {ms(answer.timings_ms.retrieve_ms)}
            {answer.timings_ms.rerank_ms !== undefined && <> · rerank {ms(answer.timings_ms.rerank_ms)}</>} · Claude{" "}
            {ms(answer.timings_ms.llm_ms)} · total {ms(answer.timings_ms.total_ms)}
          </p>
        </section>
      )}

      {answer && <Citations citations={answer.citations} onOpen={openSource} />}

      {result && (
        <Sources
          chunks={chunks}
          openId={openId}
          onToggle={(id, open) => setOpenId(open ? id : openId === id ? null : openId)}
          citedAs={citedAs}
          mode={result.data.mode}
        />
      )}
      {result?.kind === "retrieval_only" && (
        <p className="meta muted">Search took {ms(result.data.latency_ms)}.</p>
      )}

      <footer className="muted">
        {ATTRIBUTION}{" "}
        <a href="https://www.theifab.com/laws-of-the-game-documents/" target="_blank" rel="noreferrer">
          Official documents
        </a>
        . Unofficial project, not affiliated with IFAB. ·{" "}
        <a href="https://github.com/Aayush0003/football-rag" target="_blank" rel="noreferrer">
          Source code and evaluation
        </a>
      </footer>
    </div>
  );
}
