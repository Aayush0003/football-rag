interface Located {
  law: number | null;
  page_start: number;
  page_end: number;
  chunk_id: string;
}

export function location(x: Located): string {
  const pages = x.page_start === x.page_end ? `p. ${x.page_start}` : `pp. ${x.page_start}–${x.page_end}`;
  // citations carry no chapter field, but every chunk id starts with its chapter
  const where = x.chunk_id.startsWith("law_changes/") ? "Law changes 2026/27" : x.law ? `Law ${x.law}` : "Laws of the Game";
  return `${where}, ${pages}`;
}

/** Drops the heading line (shown separately as the title). */
export function body(text: string): string {
  const i = text.indexOf("\n");
  return i === -1 ? text : text.slice(i + 1).trim();
}

export function ms(value: number | undefined): string {
  if (value === undefined) return "–";
  return value >= 1000 ? `${(value / 1000).toFixed(1)} s` : `${Math.round(value)} ms`;
}
