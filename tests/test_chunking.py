"""Deterministic chunking tests with neutral, non-clinical fixture text."""

from __future__ import annotations

import re

import pytest

_ID_RE = re.compile(r"^D(\d{2,})-P(\d{2,})-C(\d{2,})$")

_PARAGRAPHS = [
    "The survey team records plot boundaries with a handheld receiver and sketches each "
    "corner in the field notebook. Every measurement is repeated twice and the average is "
    "written beside the sketch so that later readers can follow the calculation.",
    "Sediment samples are dried on labelled trays, sieved into three fractions, and weighed "
    "on a bench balance. The tray label carries the site code, depth, and collection date. "
    "A second observer checks the label before the tray enters the storage cabinet.",
    "Laboratory benches are wiped before and after each batch. Glassware is rinsed with "
    "deionised water, dried upside down, and returned to the marked shelf. Any breakage is "
    "recorded in the incident log with the time and the initials of the person on duty.",
    "Data entry uses a fixed template with columns for plot identifier, observer, replicate "
    "number, and notes. Free-text notes are kept short and factual. At the end of the week "
    "the template is exported and compared against the paper notebook for missing rows.",
    "A calibration check is run at the start of every session using the reference block. "
    "The reading is written in the log even when it falls inside the expected range. If the "
    "reading drifts, the instrument is set aside and the supervisor is notified.",
    "Field photographs are named with the site code and a two-digit sequence number. The "
    "photograph list is reconciled with the notebook before the team leaves the site, and "
    "any missing frame is retaken while the light is still consistent.",
]


def _long_text() -> str:
    # Repeat the neutral paragraphs into a ~900-word document.
    return "\n\n".join(_PARAGRAPHS * 4)


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


@pytest.fixture
def chunking(module_loader):
    return module_loader("rag.chunking")


def test_chunk_ids_are_deterministic_and_well_formed(chunking):
    text = _long_text()
    first = chunking.chunk_text(text, doc_id="D07", page=2, section="Methods")
    second = chunking.chunk_text(text, doc_id="D07", page=2, section="Methods")

    assert len(first) > 1
    assert [chunk["chunk_id"] for chunk in first] == [
        chunk["chunk_id"] for chunk in second
    ]
    assert [chunk["text"] for chunk in first] == [chunk["text"] for chunk in second]

    ids = [chunk["chunk_id"] for chunk in first]
    assert len(ids) == len(set(ids)), "chunk IDs must be unique"
    for index, chunk_id in enumerate(ids, start=1):
        match = _ID_RE.match(chunk_id)
        assert match, f"invalid chunk id {chunk_id!r}"
        assert match.group(1) == "07"
        assert match.group(2) == "02"
        assert int(match.group(3)) == index


def test_chunk_word_counts_within_target(chunking):
    chunks = chunking.chunk_text(_long_text(), doc_id="D01", page=1)
    counts = [len(chunk["text"].split()) for chunk in chunks]

    assert counts, "expected at least one chunk"
    for index, chunk in enumerate(chunks):
        declared = chunk.get("word_count")
        actual = len(chunk["text"].split())
        assert declared == actual, f"word_count mismatch in chunk {index}: {declared} != {actual}"
        assert actual <= 250, f"chunk {index} exceeds 250 words: {actual}"

    # 150-250 is the target. A tail chunk may be shorter in a reasonable
    # implementation, but it must not be a trivial fragment.
    for index, count in enumerate(counts):
        if index < len(counts) - 1:
            assert 150 <= count <= 250, f"non-tail chunk {index} has {count} words"
        else:
            assert count >= 50, f"tail chunk is too small: {count} words"
    assert sum(1 for count in counts if 150 <= count <= 250) >= len(counts) - 1


def test_consecutive_chunks_overlap(chunking):
    chunks = chunking.chunk_text(_long_text(), doc_id="D01", page=1)
    assert len(chunks) >= 2

    for left, right in zip(chunks, chunks[1:]):
        left_tail = _tokens(left["text"])[-40:]
        right_head = _tokens(right["text"])[:60]
        shared = set(left_tail) & set(right_head)
        assert shared, "consecutive chunks must share overlapping words"


def test_chunks_carry_provenance(chunking):
    chunks = chunking.chunk_text(
        _long_text(), doc_id="D04", page=3, section="Sampling procedure"
    )
    for chunk in chunks:
        assert chunk["doc_id"] == "D04"
        assert chunk["page"] == 3
        assert chunk["section"] == "Sampling procedure"
        assert isinstance(chunk["text"], str) and chunk["text"].strip()
        assert isinstance(chunk["chunk_id"], str)
        assert chunk["word_count"] == len(chunk["text"].split())


def test_no_text_duplication_without_overlap_budget(chunking):
    chunks = chunking.chunk_text(
        _long_text(), doc_id="D01", page=1, target_words=200, overlap_words=30
    )
    assert len(chunks) >= 2
    # The overlap is bounded: neighbouring chunks must not be identical.
    for left, right in zip(chunks, chunks[1:]):
        assert left["text"].strip() != right["text"].strip()


def test_clean_extracted_text_collapses_whitespace(chunking):
    messy = "First line.\r\n\r\n\r\n   Second\tline  with   spaces.\n\nThird line."
    cleaned = chunking.clean_extracted_text(messy)

    assert isinstance(cleaned, str)
    assert "  " not in cleaned
    assert "\r" not in cleaned
    assert "\t" not in cleaned
    assert "First line." in cleaned
    assert "Second line with spaces." in cleaned
    assert "Third line." in cleaned
