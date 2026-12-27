import { Fragment } from "react";

interface Props {
  text: string;
  /** Citation numbers that exist; any other [n] stays plain text. */
  known: Set<number>;
  onCite: (n: number) => void;
}

/** Shows the answer, turning each [n] marker into a button that jumps to that source. */
export function AnswerText({ text, known, onCite }: Props) {
  const parts = text.split(/(\[\d+\])/g);
  return (
    <p className="answer-text">
      {parts.map((part, i) => {
        const m = /^\[(\d+)\]$/.exec(part);
        const n = m ? Number(m[1]) : NaN;
        if (m && known.has(n)) {
          return (
            <button
              key={i}
              type="button"
              className="cite"
              onClick={() => onCite(n)}
              aria-label={`Show source ${n}`}
            >
              {n}
            </button>
          );
        }
        return <Fragment key={i}>{part}</Fragment>;
      })}
    </p>
  );
}
