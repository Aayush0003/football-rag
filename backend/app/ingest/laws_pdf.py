"""Extract structured text from the IFAB Laws of the Game PDF (2026/27 layout).

The PDF has no bookmarks, so structure comes from fonts and sizes:
  - Law divider page: "Law" at ~45 pt and the number at ~232 pt
  - Next page: the Law title at ~33 pt (may be split over lines, sometimes out of order)
  - Numbered section heading, e.g. "1. Direct free kick": font "Roag-ExtraBold"
  - Sub-heading, e.g. "Handling the ball": font "Roag-Bold" (heading font family), not a bullet
  - Body text: ~9 pt.  Footer and page numbers: 6 pt (dropped)
  - Diagram labels: other sizes, or bare "1"/"2c" tokens at body size (dropped)

Two parts are extracted:
  - extract_laws():        Laws 1–17
  - extract_law_changes(): the "Law changes 2026/27" chapter. In its "amended text" boxes,
    old wording is struck through with a drawn line; those words are kept as
    "[deleted: …]" so both old and new wording survive.
"""

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import pymupdf

LineKind = Literal["part", "law", "section", "subsection", "text"]

BODY_MIN_SIZE = 8.8  # body text is 9.0–9.2 pt
BODY_MAX_SIZE = 10.0
TITLE_SIZE = 33.0
LAW_NUMBER_MIN_SIZE = 200.0
CHAPTER_MIN_SIZE = 40.0  # big cover headings ("Law", "Glossary", "Video assistant referee…")

_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")
_NUMBERED_HEADING = re.compile(r"^\d+\.\s+\S")
_DIAGRAM_LABEL = re.compile(r"^\d{1,2}[a-z]?$")  # "1", "2c", "11" in signal/handball figures
_LAW_REF = re.compile(r"^Law (\d+)\b")  # "Law 3 – The Players (p. 60)"
_TOPIC_HEADINGS = ("Video assistant referee",)  # law-level headings in the changes chapter


@dataclass
class Line:
    text: str
    page: int  # 1-based PDF page
    kind: LineKind


@dataclass
class Law:
    number: int
    title: str
    start_page: int
    end_page: int
    lines: list[Line] = field(default_factory=list)

    @property
    def label(self) -> str:
        return f"Law {self.number} – {self.title}"


@dataclass
class _RawLine:
    text: str
    size: float
    font: str
    y: float  # baseline, for top-to-bottom sorting
    x: float


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", _CONTROL_CHARS.sub("", text)).strip()


def classify(font: str, text: str) -> LineKind | None:
    """Kind of a body-size line, or None if it is noise (a diagram label)."""
    if _DIAGRAM_LABEL.match(text):
        return None
    heading_font = font.startswith("Roag")  # body text is Cambria; headings use Roag
    if heading_font and "ExtraBold" in font:
        # Numbered ("1. Direct free kick") is a section; unnumbered is a table/box heading.
        return "section" if _NUMBERED_HEADING.match(text) else "subsection"
    if heading_font and "Bold" in font and not text.startswith("•"):
        return "subsection"
    return "text"


# --- reading lines from a page -------------------------------------------------------


def _page_lines(page: pymupdf.Page) -> list[_RawLine]:
    out = []
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            spans = [s for s in line["spans"] if s["text"].strip()]
            if not spans:
                continue
            text = _clean("".join(s["text"] for s in line["spans"]))
            size = max(s["size"] for s in spans)
            out.append(
                _RawLine(text, size, spans[0]["font"], spans[0]["origin"][1], line["bbox"][0])
            )
    return out


def _strike_segments(page: pymupdf.Page) -> list[tuple[float, float, float]]:
    """Horizontal drawn lines as (x0, x1, y). Some are strike-throughs, some underlines."""
    segs = []
    for d in page.get_drawings():
        if d["type"] != "s":
            continue
        for item in d["items"]:
            if item[0] == "l":
                p1, p2 = item[1], item[2]
                if abs(p1.y - p2.y) < 0.5 and abs(p2.x - p1.x) > 2:
                    segs.append((min(p1.x, p2.x), max(p1.x, p2.x), p1.y))
    return segs


def _is_struck(char: dict, baseline: float, size: float, segs) -> bool:
    """A strike-through crosses the middle of the letters, above the baseline.
    An underline sits just below the baseline, so it does not match."""
    cx = (char["bbox"][0] + char["bbox"][2]) / 2
    return any(
        x0 - 0.5 <= cx <= x1 + 0.5 and baseline - 0.6 * size <= y <= baseline - 0.15 * size
        for x0, x1, y in segs
    )


def _text_with_deletions(line: dict, segs) -> str:
    pieces: list[str] = []
    run: list[str] = []
    for span in line["spans"]:
        baseline, size = span["origin"][1], span["size"]
        for ch in span["chars"]:
            if segs and _is_struck(ch, baseline, size, segs):
                run.append(ch["c"])
                continue
            if run:
                deleted = _clean("".join(run))
                if deleted:
                    pieces.append(f" [deleted: {deleted}] ")
                run = []
            pieces.append(ch["c"])
    if run and _clean("".join(run)):
        pieces.append(f" [deleted: {_clean(''.join(run))}]")
    return _tidy_punctuation(_clean("".join(pieces)))


def _tidy_punctuation(text: str) -> str:
    """Remove spaces the [deleted: …] markers leave next to brackets and punctuation."""
    text = re.sub(r"\(\s+", "(", text)
    return re.sub(r"\s+([.,;:)])", r"\1", text)


def _page_lines_with_deletions(page: pymupdf.Page) -> list[_RawLine]:
    segs = _strike_segments(page)
    out = []
    for block in page.get_text("rawdict")["blocks"]:
        for line in block.get("lines", []):
            spans = [s for s in line["spans"] if "".join(c["c"] for c in s["chars"]).strip()]
            if not spans:
                continue
            text = _text_with_deletions(line, segs)
            size = max(s["size"] for s in spans)
            out.append(
                _RawLine(text, size, spans[0]["font"], spans[0]["origin"][1], line["bbox"][0])
            )
    return out


# --- Laws 1–17 ------------------------------------------------------------------------


def _law_number(lines: list[_RawLine]) -> int | None:
    for ln in lines:
        if ln.size >= LAW_NUMBER_MIN_SIZE and ln.text.isdigit():
            return int(ln.text)
    return None


def _cover_text(lines: list[_RawLine]) -> str:
    """Text of the big cover heading on a page ('' if none). Law dividers give 'Law'."""
    big = [ln for ln in lines if CHAPTER_MIN_SIZE <= ln.size < LAW_NUMBER_MIN_SIZE]
    return " ".join(ln.text for ln in sorted(big, key=lambda ln: ln.y))


def _title(lines: list[_RawLine]) -> str:
    title_lines = sorted((ln for ln in lines if abs(ln.size - TITLE_SIZE) < 1), key=lambda ln: ln.y)
    return " ".join(ln.text for ln in title_lines)


def extract_laws(pdf_path: str | Path) -> list[Law]:
    doc = pymupdf.open(pdf_path)
    laws: list[Law] = []
    current: Law | None = None

    for index, page in enumerate(doc):
        pno = index + 1
        lines = _page_lines(page)

        number = _law_number(lines)
        if number is not None:  # divider page starts a new Law
            current = Law(number=number, title="", start_page=pno, end_page=pno)
            laws.append(current)
            continue
        if current is None:
            continue
        cover = _cover_text(lines)
        if cover and cover != "Law":  # another chapter starts (VAR protocol after Law 17)
            current = None
            continue

        current.end_page = pno
        if not current.title:
            current.title = _title(lines)

        for ln in lines:
            if BODY_MIN_SIZE <= ln.size <= BODY_MAX_SIZE and ln.text:
                kind = classify(ln.font, ln.text)
                if kind is not None:
                    current.lines.append(Line(ln.text, pno, kind))

    doc.close()
    return laws


# --- "Law changes 2026/27" chapter ------------------------------------------------------


def _change_kind(ln: _RawLine) -> LineKind | None:
    kind = classify(ln.font, ln.text)
    if kind in ("subsection", "section") and "ExtraBold" in ln.font:
        if _LAW_REF.match(ln.text) or ln.text.startswith(_TOPIC_HEADINGS):
            return "law"
    return kind


def extract_law_changes(pdf_path: str | Path) -> list[Line]:
    """Lines of the 'Law changes' chapter, in reading order, with kinds:
    part (e.g. 'Details of all Law changes'), law ('Law 3 – The Players (p. 60)'),
    section ('2. Number of substitutions'), subsection ('Amended text', 'Explanation'), text.
    """
    doc = pymupdf.open(pdf_path)
    out: list[Line] = []
    inside = False

    for index, page in enumerate(doc):
        pno = index + 1
        cover = _cover_text(_page_lines(page))
        if cover.startswith("Law changes"):
            inside = True
            continue
        if not inside:
            continue
        if cover:  # next chapter (Glossary)
            break

        # Sort by baseline: on some pages the PDF stores boxes out of reading order.
        lines = sorted(_page_lines_with_deletions(page), key=lambda ln: (round(ln.y), ln.x))
        title = _title(lines)
        if title:
            out.append(Line(title, pno, "part"))
        for ln in lines:
            if BODY_MIN_SIZE <= ln.size <= BODY_MAX_SIZE and ln.text:
                kind = _change_kind(ln)
                if kind is not None:
                    out.append(Line(ln.text, pno, kind))

    doc.close()
    return out
