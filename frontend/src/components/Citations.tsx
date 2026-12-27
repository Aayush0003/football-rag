import type { Citation } from "../types";
import { location } from "./format";

interface Props {
  citations: Citation[];
  onOpen: (chunkId: string) => void;
}

/** The quoted passages Claude relied on, numbered like the markers in the answer. */
export function Citations({ citations, onOpen }: Props) {
  if (citations.length === 0) return null;
  return (
    <section aria-labelledby="citations-heading">
      <h2 id="citations-heading">Citations</h2>
      <ol className="citations">
        {citations.map((c) => (
          <li key={c.n} id={`cite-${c.n}`}>
            <span className="cite static" aria-hidden="true">
              {c.n}
            </span>
            <div>
              <button type="button" className="link" onClick={() => onOpen(c.chunk_id)}>
                {c.title}
              </button>
              <span className="muted"> · {location(c)}</span>
              {c.quotes.map((q, i) => (
                <blockquote key={i}>{q}</blockquote>
              ))}
            </div>
          </li>
        ))}
      </ol>
    </section>
  );
}
