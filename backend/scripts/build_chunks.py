"""Build rules chunks from the PDF and save them for inspection.

Usage:  uv run python -m scripts.build_chunks
Writes data/processed/rules_chunks.jsonl (git-ignored) and prints size statistics.
"""

import json
import statistics
from pathlib import Path

from app.config import get_settings
from app.ingest.chunker import Chunk, chunk_law_changes, chunk_laws
from app.ingest.laws_pdf import extract_law_changes, extract_laws
from scripts.download_laws import DEST as PDF

OUT = Path(__file__).resolve().parents[1] / "data" / "processed" / "rules_chunks.jsonl"


def build_rules_chunks(pdf: Path = PDF) -> list[Chunk]:
    s = get_settings()
    laws = chunk_laws(extract_laws(pdf), s.chunk_max_chars, s.chunk_overlap_max_chars)
    changes = chunk_law_changes(
        extract_law_changes(pdf), s.chunk_max_chars, s.chunk_overlap_max_chars
    )
    return laws + changes


def main() -> None:
    chunks = build_rules_chunks()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c.payload(), ensure_ascii=False) + "\n")

    for chapter in ("laws", "law_changes"):
        sizes = [len(c.text) for c in chunks if c.chapter == chapter]
        print(
            f"{chapter:12} {len(sizes):4} chunks | chars: min {min(sizes)}, "
            f"median {int(statistics.median(sizes))}, max {max(sizes)}"
        )
    print(f"Saved {len(chunks)} chunks → {OUT}")


if __name__ == "__main__":
    main()
