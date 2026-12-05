"""Run: pytest -q"""
from src.chunker import HEADINGS, MAX_WORDS, MIN_WORDS, create_chunks, split_sections
from src.pdf_processor import extract_lines_from_pdf

LINES = extract_lines_from_pdf("data/pib_health_transformation.pdf")


def test_all_headings_found():
    sections = split_sections(LINES)
    found = {s["title"] for s in sections}
    assert all(h in found for _, h in HEADINGS)


def test_chunk_sizes():
    chunks = create_chunks(LINES)
    assert len(chunks) > 10
    assert all(MIN_WORDS <= c["words"] <= MAX_WORDS for c in chunks)


def test_references_are_dropped():
    text = " ".join(c["text"] for c in create_chunks(LINES))
    assert "pib.gov.in/PressReleasePage" not in text


def test_key_topics_have_their_own_chunk():
    titles = " ".join(c["title"] for c in create_chunks(LINES))
    for topic in ["AB-PMJAY", "Ayushman Arogya Mandirs", "PM-ABHIM", "ABDM", "National Health Mission"]:
        assert topic in titles
