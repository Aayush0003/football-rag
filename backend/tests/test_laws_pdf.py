import re
from pathlib import Path

import pytest

from app.ingest.laws_pdf import _clean, classify, extract_laws

PDF = Path(__file__).resolve().parents[1] / "data/raw/laws_of_the_game_2026_27_en.pdf"

EXPECTED_TITLES = [
    "The Field of Play",
    "The Ball",
    "The Players",
    "The Players’ Equipment",
    "The Referee",
    "The Other Match Officials",
    "The Duration of the Match",
    "The Start and Restart of Play",
    "The Ball in and out of Play",
    "Determining the Outcome of a Match",
    "Offside",
    "Fouls and Misconduct",
    "Free Kicks",
    "The Penalty Kick",
    "The Throw-in",
    "The Goal Kick",
    "The Corner Kick",
]


# --- rules on single lines (no PDF needed) -------------------------------------------


@pytest.mark.parametrize(
    ("font", "text", "expected"),
    [
        ("Roag-ExtraBold", "1. Direct free kick", "section"),
        ("Roag-ExtraBold", "Outcome of the penalty kick", "subsection"),  # table heading
        ("Roag-Bold", "Handling the ball", "subsection"),
        ("Roag-Bold", "• a bold bullet", "text"),
        ("Cambria", "A direct free kick is awarded if", "text"),
        ("Roag-ExtraBold", "11", None),  # diagram label
        ("Cambria", "2c", None),  # diagram label
    ],
)
def test_classify(font, text, expected):
    assert classify(font, text) == expected


def test_clean_removes_control_chars_and_tabs():
    assert _clean("1.\t Direct\x07  free kick ") == "1. Direct free kick"


# --- the real PDF (skipped if not downloaded) -----------------------------------------

needs_pdf = pytest.mark.skipif(not PDF.exists(), reason="run: python -m scripts.download_laws")


@pytest.fixture(scope="module")
def laws():
    return extract_laws(PDF)


@needs_pdf
def test_all_17_laws_in_order_with_titles(laws):
    assert [law.number for law in laws] == list(range(1, 18))
    assert [law.title for law in laws] == EXPECTED_TITLES


@needs_pdf
def test_page_ranges_are_contiguous(laws):
    for prev, nxt in zip(laws, laws[1:], strict=False):
        assert prev.start_page < prev.end_page < nxt.start_page
        assert nxt.start_page == prev.end_page + 1


@needs_pdf
def test_every_law_has_text(laws):
    for law in laws:
        assert sum(ln.kind == "text" for ln in law.lines) >= 10, law.label


@needs_pdf
def test_sections_are_numbered_and_in_order(laws):
    for law in laws:
        numbers = [
            int(re.match(r"\d+", ln.text).group()) for ln in law.lines if ln.kind == "section"
        ]
        assert numbers == list(range(1, len(numbers) + 1)), law.label


@needs_pdf
def test_known_content_is_where_it_should_be(laws):
    law12 = laws[11]
    headings = [ln.text for ln in law12.lines if ln.kind != "text"]
    assert "1. Direct free kick" in headings
    assert "Handling the ball" in headings
    law11_text = " ".join(ln.text for ln in laws[10].lines)
    assert "offside position" in law11_text


@needs_pdf
def test_no_footers_page_numbers_or_control_chars(laws):
    for law in laws:
        for ln in law.lines:
            assert "Laws of the Game 2026/27 |" not in ln.text
            assert not ln.text.isdigit()
            assert not re.search(r"[\x00-\x08\x0b-\x1f]", ln.text)
