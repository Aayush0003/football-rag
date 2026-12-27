import type { Chunk } from "../types";
import { body, location } from "./format";

interface Props {
  chunks: Chunk[];
  openId: string | null;
  onToggle: (chunkId: string, open: boolean) => void;
  /** chunk_id -> citation number, so cited sources are marked. */
  citedAs: Map<string, number>;
  mode: string;
}

function Badges({ c, mode }: { c: Chunk; mode: string }) {
  const badges: { label: string; title: string }[] = [];
  if (c.rerank_score !== null)
    badges.push({ label: `rerank ${c.rerank_score.toFixed(2)}`, title: "Cross-encoder relevance score (higher is better)" });
  else
    badges.push({
      label: `score ${c.score.toFixed(3)}`,
      title: mode.startsWith("hybrid") ? "RRF fusion score" : mode === "bm25" ? "BM25 score" : "Cosine similarity",
    });
  if (c.first_stage_rank !== null)
    badges.push({ label: `before rerank #${c.first_stage_rank}`, title: "Rank after hybrid fusion, before the reranker" });
  badges.push({
    label: c.dense_rank === null ? "dense –" : `dense #${c.dense_rank}`,
    title: "Rank in the meaning-based (embedding) search; – means not in its top 50",
  });
  badges.push({
    label: c.bm25_rank === null ? "BM25 –" : `BM25 #${c.bm25_rank}`,
    title: "Rank in the keyword (BM25) search; – means not in its top 50",
  });
  const showRanks = mode.startsWith("hybrid");
  return (
    <span className="badges">
      {badges
        .filter((b) => showRanks || !(b.label.startsWith("dense") || b.label.startsWith("BM25")))
        .map((b) => (
          <span key={b.label} className="badge" title={b.title}>
            {b.label}
          </span>
        ))}
    </span>
  );
}

/** Every retrieved chunk, in rank order, with its scores. Click to read the rule text. */
export function Sources({ chunks, openId, onToggle, citedAs, mode }: Props) {
  if (chunks.length === 0) return null;
  return (
    <section aria-labelledby="sources-heading">
      <h2 id="sources-heading">Retrieved sources ({chunks.length})</h2>
      <ul className="sources">
        {chunks.map((c) => {
          const n = citedAs.get(c.chunk_id);
          return (
            <li key={c.chunk_id} id={`src-${c.chunk_id}`}>
              <details open={openId === c.chunk_id} onToggle={(e) => onToggle(c.chunk_id, e.currentTarget.open)}>
                <summary>
                  <span className="rank">#{c.rank}</span>
                  <span className="src-title">
                    {n !== undefined && (
                      <span className="cite static" aria-label={`cited as ${n}`}>
                        {n}
                      </span>
                    )}
                    {c.title}
                    <span className="muted"> · {location(c)}</span>
                  </span>
                  <Badges c={c} mode={mode} />
                </summary>
                <div className="src-body">
                  <p>{body(c.text)}</p>
                  <a href={c.url} target="_blank" rel="noreferrer">
                    Open the IFAB page
                  </a>
                  <code className="muted">{c.chunk_id}</code>
                </div>
              </details>
            </li>
          );
        })}
      </ul>
    </section>
  );
}
