from pathlib import Path

import pytest

from app.ingest.chunker import chunk_law_changes, chunk_laws, paragraphs
from app.ingest.laws_pdf import Law, Line, extract_law_changes, extract_laws

PDF = Path(__file__).resolve().parents[1] / "data/raw/laws_of_the_game_2026_27_en.pdf"
MAX = 1500


def T(text, page=1):
    return Line(text, page, "text")


def make_law(lines, number=12, title="Fouls and Misconduct"):
    return Law(number=number, title=title, start_page=1, end_page=9, lines=lines)


def body(chunk) -> str:
    """Chunk text without its heading-path line."""
    return chunk.text.split("\n\n", 1)[1]


# --- paragraphs --------------------------------------------------------------------------


def test_wrapped_lines_join_and_bullets_split():
    paras = paragraphs(
        [
            T("A direct free kick is awarded if a player"),
            T("commits any of the following offences:"),
            T("• charges"),
            T("• jumps at an"),
            T("opponent"),
        ]
    )
    assert [p for p, _ in paras] == [
        "A direct free kick is awarded if a player commits any of the following offences:",
        "• charges",
        "• jumps at an opponent",
    ]


def test_word_broken_with_hyphen_is_rejoined():
    assert paragraphs([T("an obvious goal-"), T("scoring opportunity.")])[0][0] == (
        "an obvious goal-scoring opportunity."
    )


def test_paragraph_keeps_page_it_starts_on():
    assert paragraphs([T("starts here and", page=5), T("ends here.", page=6)]) == [
        ("starts here and ends here.", 5)
    ]


def test_deletion_split_over_lines_becomes_one_marker():
    paras = paragraphs(
        [T("[deleted: All items of jewellery are]"), T("[deleted: forbidden.] New.")]
    )
    assert paras[0][0] == "[deleted: All items of jewellery are forbidden.] New."


# --- structure ------------------------------------------------------------------------------


def test_sections_never_share_a_chunk():
    law = make_law(
        [
            Line("1. Direct free kick", 1, "section"),
            T("Text about direct free kicks."),
            Line("2. Indirect free kick", 2, "section"),
            T("Text about indirect free kicks."),
        ]
    )
    chunks = chunk_laws([law])
    assert [c.section for c in chunks] == ["1. Direct free kick", "2. Indirect free kick"]
    assert "indirect" not in chunks[0].text.lower()


def test_heading_path_and_subsection_labels_are_in_text():
    law = make_law(
        [
            Line("1. Direct free kick", 1, "section"),
            Line("Handling the ball", 1, "subsection"),
            T("It is an offence if a player deliberately touches the ball."),
        ]
    )
    (chunk,) = chunk_laws([law])
    assert chunk.text.startswith("Law 12 – Fouls and Misconduct > 1. Direct free kick\n\n")
    assert "Handling the ball\nIt is an offence" in chunk.text
    assert chunk.subsections == ["Handling the ball"]


def test_small_subsections_are_packed_together():
    law = make_law(
        [Line("4. Disciplinary action", 1, "section")]
        + [x for i in range(3) for x in (Line(f"Sub {i}", 1, "subsection"), T(f"Short {i}."))]
    )
    (chunk,) = chunk_laws([law])
    assert chunk.subsections == ["Sub 0", "Sub 1", "Sub 2"]


def test_long_section_is_split_under_limit_with_overlap():
    paras = [T(f"Paragraph {i}. " + "word " * 60 + "end.") for i in range(12)]  # ~320 chars each
    law = make_law([Line("1. Long section", 1, "section"), *paras])
    chunks = chunk_laws([law], max_chars=MAX, overlap_max=400)
    assert len(chunks) > 1
    for c in chunks:
        assert len(body(c)) <= MAX
    # The last paragraph of a piece is repeated at the start of the next piece.
    last_of_first = body(chunks[0]).split("\n")[-1]
    assert body(chunks[1]).startswith(last_of_first)
    # Every paragraph survives.
    joined = " ".join(c.text for c in chunks)
    assert all(f"Paragraph {i}." in joined for i in range(12))


def test_ids_are_unique_and_stable():
    law = make_law([Line("1. A", 1, "section"), T("x."), Line("2. B", 1, "section"), T("y.")])
    first = [c.chunk_id for c in chunk_laws([law])]
    assert first == [c.chunk_id for c in chunk_laws([law])]
    assert len(set(first)) == len(first)
    assert first[0] == "laws/law-12/1-a/0"


def test_change_entries_carry_law_number_and_part():
    lines = [
        Line("Details of all Law changes", 170, "part"),
        Line("Law 3 – The Players (p. 60)", 170, "law"),
        Line("2. Number of substitutions", 170, "section"),
        Line("Amended text", 170, "subsection"),
        T("a maximum of [deleted: six] eight may be used.", 170),
        Line("Explanation", 170, "subsection"),
        T("Teams may now use eight substitutes.", 170),
    ]
    (chunk,) = chunk_law_changes(lines)
    assert chunk.law == 3 and chunk.law_title == "The Players"
    assert chunk.part == "Details of all Law changes"
    assert chunk.chapter == "law_changes"
    assert chunk.subsections == ["Amended text", "Explanation"]
    assert chunk.text.startswith(
        "Law changes 2026/27 > Details of all Law changes > Law 3 – The Players (p. 60)"
        " > 2. Number of substitutions"
    )


# --- the real PDF ----------------------------------------------------------------------------

needs_pdf = pytest.mark.skipif(not PDF.exists(), reason="run: python -m scripts.download_laws")


@pytest.fixture(scope="module")
def real():
    laws = extract_laws(PDF)
    change_lines = extract_law_changes(PDF)
    return laws, change_lines, chunk_laws(laws) + chunk_law_changes(change_lines)


@needs_pdf
def test_real_chunks_metadata_and_ids(real):
    _, _, chunks = real
    assert len({c.chunk_id for c in chunks}) == len(chunks)
    for c in chunks:
        assert c.source_type == "rules"
        assert c.chapter in ("laws", "law_changes")
        assert c.url.startswith("https://") and "IFAB" in c.license
        assert c.page_start <= c.page_end
        assert body(c).strip()


@needs_pdf
def test_real_chunks_cover_every_law(real):
    _, _, chunks = real
    assert {c.law for c in chunks if c.chapter == "laws"} == set(range(1, 18))


@needs_pdf
def test_real_chunks_respect_size_limit(real):
    _, _, chunks = real
    for c in chunks:
        # Only a single paragraph that is itself longer than the limit may exceed it.
        assert len(body(c)) <= MAX or "\n" not in body(c).strip(), c.chunk_id


@needs_pdf
def test_no_extracted_text_is_lost(real):
    laws, change_lines, chunks = real
    all_text = " ".join(c.text for c in chunks)
    lines = [ln for law in laws for ln in law.lines] + change_lines
    missing = [ln.text for ln in lines if ln.kind == "text" and ln.text[:40] not in all_text]
    # Deletion markers can be merged across lines, which changes the line start.
    missing = [m for m in missing if not m.startswith("[deleted:")]
    assert missing == []


@needs_pdf
def test_real_change_chunk_keeps_old_and_new_wording(real):
    _, _, chunks = real
    jewellery = [
        c
        for c in chunks
        if c.chapter == "law_changes" and c.law == 4 and "Safety" in (c.section or "")
    ]
    assert jewellery
    text = jewellery[0].text
    assert "[deleted: All items of jewellery" in text
    assert "Accessories are permitted" in text
    assert "Explanation" in jewellery[0].subsections


def test_ids_ignore_deleted_words_and_page_refs():
    lines = [
        Line("Details of all Law changes", 185, "part"),
        Line("Video assistant referee (VAR) protocol (p. 153, 154)", 185, "law"),
        Line("2. Reviewable [deleted: match-changing] decisions/incidents", 185, "section"),
        T("text.", 185),
    ]
    (chunk,) = chunk_law_changes(lines)
    assert chunk.chunk_id == (
        "law_changes/details-of-all-law-changes/video-assistant-referee-var-protocol"
        "/2-reviewable-decisions-incidents/0"
    )
