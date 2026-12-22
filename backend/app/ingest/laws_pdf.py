"""Extract Laws 1–17 from the IFAB Laws of the Game PDF, keeping their structure.

The PDF has no bookmarks, so structure comes from fonts and sizes (2026/27 layout):
  - Law divider page: "Law" at ~45 pt and the number at ~232 pt
  - Next page: the Law title at ~33 pt (may be split over lines, sometimes out of order)
  - Numbered section heading, e.g. "1. Direct free kick": bold font family "…ExtraBold"
  - Sub-heading, e.g. "Handling the ball": font "…Bold", not a bullet
  - Body text: ~9 pt.  Footer and page numbers: 6 pt (dropped)
  - Diagram labels: other sizes, or bare "1"/"2c" tokens at body size (dropped)
"""

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import pymupdf

LineKind = Literal["section", "subsection", "text"]

BODY_MIN_SIZE = 8.8  # body text is 9.0–9.2 pt
BODY_MAX_SIZE = 10.0
TITLE_SIZE = 33.0
LAW_NUMBER_MIN_SIZE = 200.0
CHAPTER_MIN_SIZE = 40.0  # big cover headings ("Law", "Video assistant referee (VAR) protocol")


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
    y: float


_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")
_NUMBERED_HEADING = re.compile(r"^\d+\.\s+\S")
_DIAGRAM_LABEL = re.compile(r"^\d{1,2}[a-z]?$")  # "1", "2c", "11" in signal/handball figures


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", _CONTROL_CHARS.sub("", text)).strip()


def _page_lines(page: pymupdf.Page) -> list[_RawLine]:
    out = []
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            spans = [s for s in line["spans"] if s["text"].strip()]
            if not spans:
                continue
            text = _clean("".join(s["text"] for s in line["spans"]))
            size = max(s["size"] for s in spans)
            out.append(_RawLine(text, size, spans[0]["font"], line["bbox"][1]))
    return out


def classify(font: str, text: str) -> LineKind | None:
    """Kind of a body-size line, or None if it is noise (a diagram label)."""
    if _DIAGRAM_LABEL.match(text):
        return None
    if "ExtraBold" in font:
        # Numbered ("1. Direct free kick") is a section; unnumbered is a table/box heading.
        return "section" if _NUMBERED_HEADING.match(text) else "subsection"
    if "Bold" in font and not text.startswith("•"):
        return "subsection"
    return "text"


def _law_number(lines: list[_RawLine]) -> int | None:
    for ln in lines:
        if ln.size >= LAW_NUMBER_MIN_SIZE and ln.text.isdigit():
            return int(ln.text)
    return None


def _is_other_chapter(lines: list[_RawLine]) -> bool:
    """A big cover heading that is not a Law divider, e.g. the VAR protocol after Law 17."""
    return any(
        ln.size >= CHAPTER_MIN_SIZE and ln.size < LAW_NUMBER_MIN_SIZE and ln.text != "Law"
        for ln in lines
    )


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
        if _is_other_chapter(lines):  # past Law 17
            current = None
            continue

        current.end_page = pno
        if not current.title:
            title_lines = sorted(
                (ln for ln in lines if abs(ln.size - TITLE_SIZE) < 1), key=lambda ln: ln.y
            )
            current.title = " ".join(ln.text for ln in title_lines)

        for ln in lines:
            if BODY_MIN_SIZE <= ln.size <= BODY_MAX_SIZE and ln.text:
                kind = classify(ln.font, ln.text)
                if kind is not None:
                    current.lines.append(Line(ln.text, pno, kind))

    doc.close()
    return laws
