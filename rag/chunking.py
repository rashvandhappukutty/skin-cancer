"""Deterministic, provenance-preserving chunking for the SKIN-FUSE corpus.

This module only reorganises text that was extracted from a real stored source.
It never paraphrases, summarises, or invents medical content.  Cleaning is
limited to whitespace normalisation and removal of navigation/boilerplate lines;
the sentence content itself is preserved verbatim.

Public API (see ``docs/INTERFACE_CONTRACTS.md`` section 7):

``clean_extracted_text(text) -> str``
``chunk_text(text, doc_id, page, section="", target_words=200,
           overlap_words=30, source=None) -> list[dict]``

Chunk IDs follow ``D{doc:02d}-P{page:02d}-C{chunk:02d}`` and are deterministic for
the same input text and metadata.
"""

from __future__ import annotations

import hashlib
import html as _html
import re
from collections import Counter

__all__ = ["chunk_text", "clean_extracted_text"]

#: Chunk size bounds from the manual: roughly 150-250 words, target 200.
_MIN_WORDS = 150
_MAX_WORDS = 250

_HORIZONTAL_WS = re.compile(r"[ \t\f\v]+")
_MULTI_NEWLINE = re.compile(r"\n{3,}")
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")
_URL_ONLY = re.compile(r"^(?:https?://|www\.)\S+$", re.IGNORECASE)

#: Standalone navigation / boilerplate lines seen in publisher HTML.
_BOILERPLATE_LINE = re.compile(
    r"^(?:"
    r"skip\s+to\s+(?:main\s+)?content"
    r"|back\s+to\s+top"
    r"|(?:next|previous)\s+page"
    r"|you\s+are\s+here:?"
    r"|on\s+this\s+page"
    r"|in\s+this\s+section"
    r"|table\s+of\s+contents"
    r"|print(?:\s+this\s+(?:page|article))?"
    r"|email(?:\s+this\s+(?:page|article))?"
    r"|share(?:\s+this\s+(?:page|article))?"
    r"|follow\s+us"
    r"|menu"
    r"|search"
    r"|close"
    r"|cookie(?:s)?(?:\s+(?:policy|settings|notice))?"
    r"|accept\s+(?:all\s+)?cookies"
    r"|download\s+guidance\s*\(pdf\)"
    r")$",
    re.IGNORECASE,
)

#: Conservative running-header heuristic for PDFs / repeated print headers.
_RUNNING_HEADER_MARKERS = re.compile(
    r"(?:\bpage\s+\d+(?:\s+of\s+\d+)?\b|\s\|\s|\s/\s|•|©|all\s+rights\s+reserved"
    r"|confidential\s+working\s+manual)",
    re.IGNORECASE,
)

_ABBREVIATIONS = {
    "al", "approx", "ca", "cf", "co", "dr", "ed", "eds", "e.g", "etc", "fig",
    "figs", "i.e", "inc", "jr", "ltd", "mr", "mrs", "ms", "no", "p", "pp",
    "prof", "ref", "refs", "sr", "st", "u.k", "u.s", "vol", "vs",
}


def _collapse_inline(text: str) -> str:
    return _HORIZONTAL_WS.sub(" ", text.replace("\u00a0", " ")).strip()


def _is_boilerplate_line(line: str) -> bool:
    if not line:
        return True
    if _BOILERPLATE_LINE.match(line):
        return True
    # A bare horizontal rule / separator character.
    if re.fullmatch(r"[-_=|•·\s]+", line):
        return True
    return False


def _is_repeated_running_header(line: str, count: int) -> bool:
    if count < 3:
        return False
    if len(line) > 120:
        return False
    if not _RUNNING_HEADER_MARKERS.search(line):
        return False
    # Never drop a line that looks like a normal sentence of clinical prose.
    if line.endswith(".") and count < 6:
        return False
    return True


def clean_extracted_text(text: str) -> str:
    """Normalise whitespace and strip detectable navigation boilerplate.

    Only line-level navigation/running-header noise is removed.  Words,
    punctuation, numbers and sentence order are untouched, so every surviving
    passage remains a verbatim excerpt of the stored source document.
    """

    if not text:
        return ""

    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u00a0", " ").replace("\u200b", "").replace("\ufeff", "")
    if "&" in text:
        text = _html.unescape(text)

    lines: list[str] = []
    for raw_line in text.split("\n"):
        line = _collapse_inline(raw_line)
        if not line:
            lines.append("")
            continue
        if _is_boilerplate_line(line):
            # Preserve a paragraph boundary where the removed line sat between
            # two blocks of text.
            if lines and lines[-1] != "":
                lines.append("")
            continue
        lines.append(line)

    counts = Counter(line for line in lines if line)
    kept: list[str] = []
    for line in lines:
        if line and _is_repeated_running_header(line, counts[line]):
            if kept and kept[-1] != "":
                kept.append("")
            continue
        kept.append(line)

    cleaned = "\n".join(kept)
    cleaned = _MULTI_NEWLINE.sub("\n\n", cleaned)
    return cleaned.strip()


def _ends_with_abbreviation(sentence: str) -> bool:
    match = re.search(r"([A-Za-z][A-Za-z.]*)\.$", sentence.strip())
    if not match:
        return False
    token = match.group(1).lower()
    if token in _ABBREVIATIONS:
        return True
    # Single-letter initials such as "J." and dotted abbreviations like "U.S."
    if len(token) == 1 and token.isalpha():
        return True
    if re.fullmatch(r"(?:[a-z]\.)+[a-z]", token):
        return True
    return False


def _split_sentences(paragraph: str) -> list[str]:
    """Split prose into sentences while keeping common abbreviations intact."""

    paragraph = _collapse_inline(paragraph)
    if not paragraph:
        return []
    pieces = _SENTENCE_SPLIT.split(paragraph)
    sentences: list[str] = []
    for piece in pieces:
        piece = piece.strip()
        if not piece:
            continue
        if sentences and _ends_with_abbreviation(sentences[-1]):
            sentences[-1] = f"{sentences[-1]} {piece}"
        else:
            sentences.append(piece)
    return sentences


def _split_oversized_sentence(sentence: str, target_words: int, overlap_words: int) -> list[str]:
    """Word-window fallback for pathological sentences with no punctuation."""

    words = sentence.split()
    if len(words) <= _MAX_WORDS:
        return [sentence]
    windows: list[str] = []
    step = max(1, target_words - overlap_words)
    start = 0
    while start < len(words):
        windows.append(" ".join(words[start : start + target_words]))
        if start + target_words >= len(words):
            break
        start += step
    return windows


def _sentences_from_text(text: str, target_words: int, overlap_words: int) -> list[str]:
    sentences: list[str] = []
    for paragraph in re.split(r"\n\s*\n", text):
        paragraph = paragraph.replace("\n", " ").strip()
        if not paragraph:
            continue
        for sentence in _split_sentences(paragraph):
            sentences.extend(_split_oversized_sentence(sentence, target_words, overlap_words))
    return sentences


def _doc_number(doc_id: str) -> int:
    match = re.fullmatch(r"[Dd]?0*(\d+)", str(doc_id).strip())
    if not match:
        raise ValueError(f"doc_id must look like 'D01', got {doc_id!r}")
    return int(match.group(1))


def _source_metadata(source: dict | None) -> dict:
    source = source or {}

    def pick(*keys: str, default: str = "") -> str:
        for key in keys:
            value = source.get(key)
            if value not in (None, ""):
                return str(value)
        return default

    return {
        "source_title": pick("source_title", "title"),
        "publisher": pick("publisher"),
        "source_version": pick("source_version", "version"),
        "source_date": pick("source_date", "date"),
        "url_or_path": pick("url_or_path", "url", "local_path"),
        "license_permission": pick("license_permission", "license"),
        "review_status": pick("review_status", default="pending_review"),
    }


def _make_chunk(
    text: str,
    *,
    doc_num: int,
    page: int,
    chunk_index: int,
    section: str,
    metadata: dict,
) -> dict:
    text = text.strip()
    return {
        "chunk_id": f"D{doc_num:02d}-P{page:02d}-C{chunk_index:02d}",
        "doc_id": f"D{doc_num:02d}",
        "source_title": metadata["source_title"],
        "publisher": metadata["publisher"],
        "source_version": metadata["source_version"],
        "source_date": metadata["source_date"],
        "url_or_path": metadata["url_or_path"],
        "license_permission": metadata["license_permission"],
        "review_status": metadata["review_status"],
        "page": page,
        "section": section,
        "word_count": len(text.split()),
        "text": text,
        "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
    }


def chunk_text(
    text: str,
    doc_id: str,
    page: int = 1,
    section: str = "",
    target_words: int = 200,
    overlap_words: int = 30,
    source: dict | None = None,
    start_chunk_index: int = 1,
) -> list[dict]:
    """Chunk ``text`` into deterministic, verbatim 150-250 word passages.

    Parameters
    ----------
    text:
        Extracted document text.  It is cleaned (whitespace/navigation only)
        before chunking; clinical wording is never rewritten.
    doc_id:
        Document identifier such as ``"D01"``.
    page:
        1-based page number.  HTML documents use ``1``; PDFs retain their real
        page number.
    section:
        Heading / section label recorded for every chunk from this call.
    target_words, overlap_words:
        Defaults of 200 and 30 words as specified by the developer manual.
    source:
        Optional provenance mapping.  Accepts either the ``data/sources.json``
        keys (``title``, ``version``, ``date``, ``url``, ``license``) or the
        chunk-contract key names (``source_title``, ``source_version``, ...).
    start_chunk_index:
        First ``C`` number to use.  Ingestion passes the next free index so
        chunk IDs stay unique across section groups of the same page.

    Returns
    -------
    list[dict]
        One dict per chunk with exactly the contract fields, in contract order.
    """

    if not isinstance(page, int) or page < 1:
        raise ValueError("page must be a positive integer")
    target = max(50, int(target_words))
    overlap = max(0, int(overlap_words))
    max_words = max(target, int(round(target * 1.25)))
    min_words = max(1, int(round(target * 0.75)))

    cleaned = clean_extracted_text(text)
    if not cleaned:
        return []

    sentences = _sentences_from_text(cleaned, target, overlap)
    word_counts = [len(sentence.split()) for sentence in sentences]
    total_words = sum(word_counts)
    if not sentences or total_words == 0:
        return []

    # Suffix sums let the packer look ahead without re-counting.
    suffix = [0] * (len(sentences) + 1)
    for index in range(len(sentences) - 1, -1, -1):
        suffix[index] = suffix[index + 1] + word_counts[index]

    doc_num = _doc_number(doc_id)
    metadata = _source_metadata(source)
    chunks: list[dict] = []
    seen_text: set[str] = set()
    chunk_index = int(start_chunk_index)
    index = 0

    while index < len(sentences):
        start = index
        words = 0
        end = index

        while end < len(sentences):
            count = word_counts[end]
            if words > 0 and words + count > max_words:
                break
            words += count
            end += 1
            if words >= target:
                remaining = suffix[end]
                if remaining == 0:
                    break
                # Absorb a short document tail rather than emitting a runt.
                if remaining < min_words and words + remaining <= max_words:
                    continue
                # If the tail is too short for its own chunk, rebalance the
                # boundary so both sides stay as close to the 150-250 range as
                # the sentence structure allows.
                if remaining < min_words and words + remaining > max_words:
                    running = 0
                    for split in range(start, len(sentences)):
                        running += word_counts[split]
                        if (
                            min_words <= running <= max_words
                            and min_words <= suffix[split + 1] <= max_words
                        ):
                            end = split + 1
                            words = running
                            break
                break

        chunk_sentences = sentences[start:end]
        chunk_body = " ".join(chunk_sentences).strip()
        if chunk_body and chunk_body not in seen_text:
            seen_text.add(chunk_body)
            chunks.append(
                _make_chunk(
                    chunk_body,
                    doc_num=doc_num,
                    page=page,
                    chunk_index=chunk_index,
                    section=section,
                    metadata=metadata,
                )
            )
            chunk_index += 1

        if end >= len(sentences):
            break

        # Sentence-boundary overlap of roughly ``overlap_words`` words.
        overlap_start = end
        accumulated = 0
        probe = end - 1
        while probe > start and accumulated < overlap:
            accumulated += word_counts[probe]
            probe -= 1
        candidate = probe + 1
        if candidate <= start or candidate >= end:
            candidate = end
        index = candidate

    return chunks
