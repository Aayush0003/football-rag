"""Turn extracted lines into retrieval chunks, split by document structure.

Rules (from CLAUDE.md: chunk by structure, not a fixed character count):
  1. Wrapped lines are joined back into paragraphs. Bullets start a new paragraph.
  2. A chunk never crosses a section boundary (Law -> numbered section).
     In the changes chapter, a boundary is one change entry ("Law 3 ... (p. 60)" + section).
  3. Sub-headings ("Handling the ball", "Amended text", "Explanation") stay inside the chunk as
     labels. Small sub-heading groups are packed together up to max_chars.
  4. A group still longer than max_chars is split between paragraphs; the next piece repeats
     the last paragraph if it is short (the "small overlap").
  5. Every chunk text starts with its heading path, e.g.
     "Law 12 – Fouls and Misconduct > 4. Disciplinary action > Cautionable offences",
     so both BM25 and the embedding model see which Law it belongs to.
"""

import re
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field

from app.ingest.laws_pdf import Law, Line
from app.ingest.sources import IFAB_LAWS_2026_27, Source

_SENTENCE_END = re.compile(r"[.:;!?)]$")
_LAW_REF = re.compile(r"^Law (\d+) – (.+?)(?: \(p\. [\d, ]+\))?$")
_ADJACENT_DELETIONS = re.compile(r"\] \[deleted: ")


@dataclass
class Chunk:
    chunk_id: str
    text: str  # heading path + body; this is what gets embedded and shown
    source_type: str
    chapter: str  # "laws" | "law_changes"
    part: str | None  # e.g. "Details of all Law changes"; None for Laws 1–17
    law: int | None
    law_title: str | None
    section: str | None
    subsections: list[str]
    page_start: int
    page_end: int
    source: str
    url: str
    license: str

    def payload(self) -> dict:
        """Metadata stored next to the vectors in Qdrant."""
        return asdict(self)


@dataclass
class _Group:
    """Paragraphs under one sub-heading (or before the first one)."""

    label: str | None
    paragraphs: list[tuple[str, int]] = field(default_factory=list)  # (text, page)

    def size(self) -> int:
        return len(self.label or "") + sum(len(p) + 1 for p, _ in self.paragraphs)


@dataclass
class _Block:
    """One chunking unit: everything under one heading path."""

    chapter: str
    part: str | None
    law: int | None
    law_title: str | None
    heading: str  # display heading for the Law/topic line
    section: str | None
    groups: list[_Group] = field(default_factory=list)


# --- lines -> paragraphs ----------------------------------------------------------------


def _join(prev: str, nxt: str) -> str:
    if prev.endswith("-") and nxt[:1].islower():  # word broken over lines: "goal-" + "scoring"
        return prev + nxt
    return f"{prev} {nxt}"


def paragraphs(lines: Iterable[Line]) -> list[tuple[str, int]]:
    """Join wrapped text lines into paragraphs; each keeps the page it starts on."""
    out: list[tuple[str, int]] = []
    for ln in lines:
        starts_new = not out or ln.text.startswith("•") or _SENTENCE_END.search(out[-1][0])
        if starts_new:
            out.append((ln.text, ln.page))
        else:
            out[-1] = (_join(out[-1][0], ln.text), out[-1][1])
    # A deletion that ran over a line break shows up as two markers; make it one.
    return [(_ADJACENT_DELETIONS.sub(" ", text), page) for text, page in out]


# --- structure -> blocks ---------------------------------------------------------------


def _blocks_from_lines(lines: list[Line], chapter: str, base: _Block) -> list[_Block]:
    """Walk lines in order, opening a new block at each law/section heading."""
    blocks: list[_Block] = []
    state = _Block(base.chapter, base.part, base.law, base.law_title, base.heading, None)
    pending_text: list[Line] = []

    def flush_text() -> None:
        if pending_text:
            if not state.groups:
                state.groups.append(_Group(None))
            state.groups[-1].paragraphs.extend(paragraphs(pending_text))
            pending_text.clear()

    def open_block(**changes) -> None:
        nonlocal state
        flush_text()
        if state.groups and any(g.paragraphs for g in state.groups):
            blocks.append(state)
        fields = {k: getattr(state, k) for k in ("part", "law", "law_title", "heading", "section")}
        fields.update(changes)
        state = _Block(chapter=chapter, **fields)

    for ln in lines:
        if ln.kind == "text":
            pending_text.append(ln)
        elif ln.kind == "subsection":
            flush_text()
            state.groups.append(_Group(ln.text))
        elif ln.kind == "section":
            open_block(section=ln.text)
        elif ln.kind == "law":
            m = _LAW_REF.match(ln.text)
            law, title = (int(m.group(1)), m.group(2)) if m else (None, None)
            open_block(law=law, law_title=title, heading=ln.text, section=None)
        elif ln.kind == "part":
            open_block(part=ln.text, law=None, law_title=None, heading=ln.text, section=None)
    open_block()
    return blocks


# --- blocks -> chunks -------------------------------------------------------------------


def _slug(text: str | None) -> str:
    if not text:
        return "intro"
    text = re.sub(r"\[deleted:[^\]]*\]", "", text)  # ids use the current wording only
    text = re.sub(r"\(p\. [\d, ]+\)", "", text)  # page refs like "(p. 153, 154)"
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:40].strip("-")


def _split_group(group: _Group, max_chars: int, overlap_max: int) -> list[_Group]:
    """Split one oversized group between paragraphs, repeating a short last paragraph."""
    pieces: list[_Group] = []
    cur = _Group(group.label)
    for para in group.paragraphs:
        candidate = _Group(group.label, [*cur.paragraphs, para])
        if cur.paragraphs and len(_render([candidate])) > max_chars:
            pieces.append(cur)
            last = cur.paragraphs[-1]
            cur = _Group(group.label)
            if len(last[0]) <= overlap_max:
                cur.paragraphs.append(last)
        cur.paragraphs.append(para)
    pieces.append(cur)
    return pieces


def _pack(groups: list[_Group], max_chars: int, overlap_max: int) -> list[list[_Group]]:
    packs: list[list[_Group]] = []
    cur: list[_Group] = []
    for group in groups:
        for piece in (
            _split_group(group, max_chars, overlap_max) if group.size() > max_chars else [group]
        ):
            if cur and len(_render([*cur, piece])) > max_chars:
                packs.append(cur)
                cur = []
            cur.append(piece)
    if cur:
        packs.append(cur)
    return packs


def _render(groups: list[_Group]) -> str:
    parts = []
    for g in groups:
        body = "\n".join(p for p, _ in g.paragraphs)
        parts.append(f"{g.label}\n{body}" if g.label else body)
    return "\n\n".join(parts)


CHAPTER_LABELS = {"laws": None, "law_changes": "Law changes 2026/27"}


def _heading_path(block: _Block) -> str:
    """e.g. 'Law changes 2026/27 > Details of all Law changes > Law 3 – … (p. 60) > 2. …'"""
    path: list[str] = []
    for item in (CHAPTER_LABELS[block.chapter], block.part, block.heading, block.section):
        if item and (not path or path[-1] != item):
            path.append(item)
    return " > ".join(path)


def chunk_blocks(
    blocks: list[_Block], source: Source, max_chars: int = 1500, overlap_max: int = 300
) -> list[Chunk]:
    chunks: list[Chunk] = []
    seen: dict[str, int] = {}
    for block in blocks:
        path = _heading_path(block)
        for pack in _pack(block.groups, max_chars, overlap_max):
            pages = [p for g in pack for _, p in g.paragraphs]
            id_parts = [
                block.chapter,
                _slug(block.part) if block.part else None,
                f"law-{block.law}"
                if block.law
                else (None if block.heading == block.part else _slug(block.heading)),
                _slug(block.section),
            ]
            base_id = "/".join(p for p in id_parts if p)
            n = seen.get(base_id, 0)
            seen[base_id] = n + 1
            chunks.append(
                Chunk(
                    chunk_id=f"{base_id}/{n}",
                    text=f"{path}\n\n{_render(pack)}",
                    source_type="rules",
                    chapter=block.chapter,
                    part=block.part,
                    law=block.law,
                    law_title=block.law_title,
                    section=block.section,
                    subsections=[g.label for g in pack if g.label],
                    page_start=min(pages),
                    page_end=max(pages),
                    source=source.name,
                    url=source.url,
                    license=source.license,
                )
            )
    return chunks


# --- public entry points ---------------------------------------------------------------


def chunk_laws(laws: list[Law], max_chars: int = 1500, overlap_max: int = 300) -> list[Chunk]:
    blocks: list[_Block] = []
    for law in laws:
        base = _Block("laws", None, law.number, law.title, law.label, None)
        blocks.extend(_blocks_from_lines(law.lines, "laws", base))
    return chunk_blocks(blocks, IFAB_LAWS_2026_27, max_chars, overlap_max)


def chunk_law_changes(
    lines: list[Line], max_chars: int = 1500, overlap_max: int = 300
) -> list[Chunk]:
    base = _Block("law_changes", None, None, None, "Law changes 2026/27", None)
    blocks = _blocks_from_lines(lines, "law_changes", base)
    return chunk_blocks(blocks, IFAB_LAWS_2026_27, max_chars, overlap_max)
