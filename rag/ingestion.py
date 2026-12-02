"""Clinical source ingestion pipeline for SKIN-FUSE Net (Agent 4).

This module fetches (optionally) and extracts verbatim text from approved or
candidate PDF and HTML melanoma guidance sources listed in ``data/sources.json``,
cleans navigation/header/footer noise, chunks passages to 150-250 words with
30-word overlap via :mod:`rag.chunking`, and writes ``data/knowledge.jsonl`` and
``data/corpus_manifest.json``.

Safety rules:
- Never fabricate clinical passages, source dates, or metadata.
- If sources cannot be fetched or read, write an empty ``knowledge.jsonl``
  and a manifest carrying ``NO_SOURCES`` (plus per-source error warnings).
- Every indexed chunk retains ``review_status`` (``"pending_review"`` until
  clinician sign-off) and full source provenance.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from collections import Counter
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any

from core import AssetMissingError, ValidationError, get_logger, settings
from rag.chunking import chunk_text, clean_extracted_text

logger = get_logger("rag.ingestion")

__all__ = [
    "extract_html_sections",
    "extract_pdf_sections",
    "fetch_source",
    "ingest_corpus",
    "load_sources",
    "main",
]

_DEFAULT_USER_AGENT = (
    "SKIN-FUSE-Net/2.0 (Research Prototype Corpus Ingestion; "
    "https://github.com/)"
)
_DECOMPOSE_TAGS = (
    "script",
    "style",
    "nav",
    "header",
    "footer",
    "aside",
    "noscript",
    "svg",
    "form",
    "button",
    "iframe",
)
_HEADING_TAGS = frozenset({"h1", "h2", "h3", "h4", "h5", "h6"})
_MAJOR_HEADING_TAGS = frozenset({"h1", "h2"})
_BLOCK_TAGS = frozenset({"p", "li", "blockquote", "dt", "dd", "pre"})
_INLINE_WS = re.compile(r"[ \t\r\n\f\v]+")
_ISO_DATE_PREFIX = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")
_PDF_PAGE_NUMBER_EDGE = re.compile(
    r"^(?:page\s+\d+(?:\s*(?:of|/)\s*\d+)?|\d{1,4}(?:\s*(?:of|/)\s*\d{1,4})?)$",
    re.IGNORECASE,
)
_META_DATE_KEYS = frozenset(
    {
        "dcterms.modified",
        "dc.date.modified",
        "dc.date",
        "article:modified_time",
        "article:published_time",
        "last-modified",
        "date",
        "pubdate",
    }
)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _collapse_inline(text: str) -> str:
    return _INLINE_WS.sub(" ", text.replace("\u00a0", " ")).strip()


def _parse_http_date(value: str | None) -> str | None:
    if not value:
        return None
    try:
        dt = parsedate_to_datetime(value.strip())
    except (TypeError, ValueError, IndexError):
        match = _ISO_DATE_PREFIX.search(value)
        return match.group(1) if match else None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).date().isoformat()


def _resolve_local_path(
    source: dict[str, Any],
    raw_dir: Path,
    *,
    custom_raw_dir: bool,
) -> Path:
    doc_id = str(source.get("doc_id") or "D00").strip()
    source_type = _infer_source_type(source)
    ext = "pdf" if source_type == "pdf" else "html"
    local_raw = source.get("local_path")
    if local_raw:
        candidate = Path(str(local_raw))
        if candidate.is_absolute():
            return candidate
        if custom_raw_dir:
            return raw_dir / candidate.name
        return settings.root_dir / candidate
    return raw_dir / f"{doc_id}.{ext}"


def _infer_source_type(source: dict[str, Any]) -> str:
    explicit = str(source.get("source_type") or "").strip().lower()
    if explicit in {"pdf", "html"}:
        return explicit
    for candidate in (source.get("local_path"), source.get("url")):
        if candidate and str(candidate).lower().split("?", 1)[0].endswith(".pdf"):
            return "pdf"
    return "html"


def load_sources(sources_path: str | Path | None = None) -> dict[str, Any]:
    """Load and validate ``data/sources.json``."""

    path = Path(sources_path) if sources_path is not None else Path(settings.corpus_sources_path)
    if not path.exists():
        raise AssetMissingError(f"Sources manifest not found: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValidationError(f"Could not read sources manifest {path}: {exc}") from exc

    if not isinstance(payload, dict) or not isinstance(payload.get("sources"), list):
        raise ValidationError(
            f"Sources manifest {path} must be a JSON object with a 'sources' list"
        )
    return payload


def fetch_source(
    source: dict[str, Any],
    dest_path: Path,
    *,
    timeout: int = 20,
) -> dict[str, Any]:
    """Download a candidate source URL to ``dest_path`` and return HTTP metadata.

    Never raises for HTTP/network errors; instead returns ``status="fetch_failed"``
    with the recorded error string so callers can fail closed without fabricating text.
    """

    import requests

    url = str(source.get("url") or "").strip()
    if not url.startswith(("http://", "https://")):
        return {
            "status": "fetch_failed",
            "http_status": None,
            "fetched_at": _now_iso(),
            "last_modified": None,
            "content_type": None,
            "bytes_downloaded": 0,
            "error": f"Unsupported or missing URL: {url!r}",
        }

    headers = {
        "User-Agent": _DEFAULT_USER_AGENT,
        "Accept": "text/html,application/xhtml+xml,application/pdf;q=0.9,*/*;q=0.8",
    }
    fetched_at = _now_iso()
    try:
        response = requests.get(
            url,
            headers=headers,
            timeout=timeout,
            allow_redirects=True,
        )
        http_status = int(response.status_code)
        response.raise_for_status()
        payload = response.content
        if not payload:
            return {
                "status": "fetch_failed",
                "http_status": http_status,
                "fetched_at": fetched_at,
                "last_modified": _parse_http_date(response.headers.get("Last-Modified")),
                "content_type": response.headers.get("Content-Type"),
                "bytes_downloaded": 0,
                "error": "Empty response body (0 bytes)",
            }

        dest_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = dest_path.with_name(dest_path.name + ".tmp")
        tmp_path.write_bytes(payload)
        os.replace(tmp_path, dest_path)

        last_modified = _parse_http_date(
            response.headers.get("Last-Modified") or response.headers.get("Date")
        )
        return {
            "status": "fetched",
            "http_status": http_status,
            "fetched_at": fetched_at,
            "last_modified": last_modified,
            "content_type": response.headers.get("Content-Type"),
            "bytes_downloaded": len(payload),
            "raw_sha256": hashlib.sha256(payload).hexdigest(),
            "error": None,
        }
    except requests.RequestException as exc:
        http_status = getattr(getattr(exc, "response", None), "status_code", None)
        return {
            "status": "fetch_failed",
            "http_status": int(http_status) if http_status is not None else None,
            "fetched_at": fetched_at,
            "last_modified": None,
            "content_type": None,
            "bytes_downloaded": 0,
            "error": f"{type(exc).__name__}: {exc}",
        }
    except OSError as exc:
        return {
            "status": "fetch_failed",
            "http_status": None,
            "fetched_at": fetched_at,
            "last_modified": None,
            "content_type": None,
            "bytes_downloaded": 0,
            "error": f"{type(exc).__name__}: {exc}",
        }


def _strip_pdf_edge_noise(pages_text: list[str]) -> list[str]:
    """Strip standalone page-number edges and lines repeated at top/bottom across >= 3 PDF pages."""

    edge_counts: Counter[str] = Counter()
    split_pages: list[list[str]] = []
    for raw in pages_text:
        lines = [_collapse_inline(line) for line in raw.replace("\r\n", "\n").split("\n")]
        non_empty = [line for line in lines if line]
        split_pages.append(lines)
        if non_empty:
            edge_counts[non_empty[0]] += 1
            if len(non_empty) > 1:
                edge_counts[non_empty[-1]] += 1

    repeated_edges = (
        {
            line
            for line, count in edge_counts.items()
            if count >= 3 and len(line) <= 120 and (not line.endswith(".") or count >= 6)
        }
        if len(pages_text) >= 3
        else set()
    )

    cleaned_pages: list[str] = []
    for lines in split_pages:
        first_idx = next((i for i, line in enumerate(lines) if line), None)
        last_idx = next((i for i in range(len(lines) - 1, -1, -1) if lines[i]), None)
        kept: list[str] = []
        for idx, line in enumerate(lines):
            if idx in {first_idx, last_idx} and (
                line in repeated_edges or bool(_PDF_PAGE_NUMBER_EDGE.match(line))
            ):
                continue
            kept.append(line)
        cleaned_pages.append("\n".join(kept))
    return cleaned_pages


def extract_pdf_sections(path: Path) -> list[tuple[int, str, str]]:
    """Extract 1-based ``(page, section, cleaned_text)`` tuples from a PDF."""

    from pypdf import PdfReader

    reader = PdfReader(str(path))
    raw_pages = [page.extract_text() or "" for page in reader.pages]
    stripped_pages = _strip_pdf_edge_noise(raw_pages)

    sections: list[tuple[int, str, str]] = []
    for page_num, page_text in enumerate(stripped_pages, start=1):
        cleaned = clean_extracted_text(page_text)
        if not cleaned:
            continue
        sections.append((page_num, f"Page {page_num}", cleaned))
    return sections


def _extract_html_metadata(soup: Any) -> dict[str, str]:
    meta_info: dict[str, str] = {}
    if soup.title and soup.title.string:
        title_text = _collapse_inline(soup.title.string)
        if title_text:
            meta_info["title"] = title_text

    for tag in soup.find_all("meta"):
        key = str(tag.get("name") or tag.get("property") or tag.get("http-equiv") or "").strip().lower()
        content = str(tag.get("content") or "").strip()
        if not key or not content:
            continue
        if key in _META_DATE_KEYS:
            match = _ISO_DATE_PREFIX.search(content)
            if match and "date" not in meta_info:
                meta_info["date"] = match.group(1)
    return meta_info


def extract_html_sections(path: Path) -> tuple[list[tuple[int, str, str]], dict[str, str]]:
    """Extract ``(1, section_heading, cleaned_text)`` tuples and HTML metadata.

    Strips ``<script>``, ``<style>``, ``<nav>``, ``<header>``, ``<footer>``,
    ``<aside>``, and similar navigation/boilerplate elements before walking
    headings and paragraph blocks.
    """

    from bs4 import BeautifulSoup, NavigableString, Tag

    raw_html = path.read_text(encoding="utf-8", errors="replace")
    soup = BeautifulSoup(raw_html, "html.parser")
    meta_info = _extract_html_metadata(soup)

    for tag_name in _DECOMPOSE_TAGS:
        for node in soup.find_all(tag_name):
            node.decompose()

    main_node = soup.find("main")
    if main_node is not None and len(_collapse_inline(main_node.get_text(" ")).split()) >= 30:
        root = main_node
    else:
        root = soup.body or soup

    sections_raw: list[tuple[str, list[str]]] = []
    current_section = meta_info.get("title") or "Document body"
    current_paragraphs: list[str] = []
    current_body_words = 0

    def flush_section() -> None:
        nonlocal current_paragraphs, current_body_words
        # Skip heading-only stubs that have no body prose.
        if current_paragraphs and current_body_words > 0:
            sections_raw.append((current_section, current_paragraphs))
        current_paragraphs = []
        current_body_words = 0

    def add_paragraph(text: str, *, is_heading: bool = False) -> None:
        nonlocal current_body_words
        collapsed = _collapse_inline(text)
        if not collapsed:
            return
        if current_paragraphs and current_paragraphs[-1] == collapsed:
            return
        current_paragraphs.append(collapsed)
        if not is_heading:
            current_body_words += len(collapsed.split())

    def has_nested_blocks(tag: Tag) -> bool:
        return tag.find(list(_HEADING_TAGS | _BLOCK_TAGS | {"tr"})) is not None

    def walk(node: Any) -> None:
        nonlocal current_section, current_paragraphs, current_body_words

        if isinstance(node, NavigableString):
            return
        if not isinstance(node, Tag):
            for child in getattr(node, "children", ()):
                walk(child)
            return

        name = (node.name or "").lower()
        if name in _HEADING_TAGS:
            heading_text = _collapse_inline(node.get_text(" ", strip=True))
            if not heading_text:
                return
            if name in _MAJOR_HEADING_TAGS or current_body_words >= 150:
                flush_section()
                current_section = heading_text
                add_paragraph(heading_text, is_heading=True)
            else:
                if current_body_words == 0 and not current_paragraphs:
                    current_section = heading_text
                add_paragraph(heading_text, is_heading=True)
            return

        if name == "tr":
            if has_nested_blocks(node):
                for child in node.children:
                    walk(child)
            else:
                cells = [
                    _collapse_inline(cell.get_text(" ", strip=True))
                    for cell in node.find_all(["th", "td"], recursive=False)
                ]
                row_text = " | ".join(cell for cell in cells if cell)
                add_paragraph(row_text)
            return

        if name in _BLOCK_TAGS:
            if not has_nested_blocks(node):
                add_paragraph(node.get_text(" ", strip=True))
                return
            inline_buf: list[str] = []
            for child in node.children:
                if isinstance(child, NavigableString):
                    inline_buf.append(str(child))
                elif isinstance(child, Tag) and (child.name or "").lower() not in (
                    _HEADING_TAGS | _BLOCK_TAGS | {"ul", "ol", "table", "tr"}
                ) and not has_nested_blocks(child):
                    inline_buf.append(child.get_text(" ", strip=True))
                else:
                    if inline_buf:
                        add_paragraph(" ".join(inline_buf))
                        inline_buf.clear()
                    walk(child)
            if inline_buf:
                add_paragraph(" ".join(inline_buf))
            return

        for child in node.children:
            walk(child)

    walk(root)
    flush_section()

    # Fallback: if a valid HTML page has prose directly inside divs without <p>/<li> tags.
    if not sections_raw:
        fallback_text = clean_extracted_text(root.get_text("\n"))
        if fallback_text:
            sections_raw.append((current_section, [fallback_text]))

    extracted: list[tuple[int, str, str]] = []
    for section_title, paragraphs in sections_raw:
        cleaned = clean_extracted_text("\n\n".join(paragraphs))
        if cleaned:
            extracted.append((1, section_title, cleaned))
    return extracted, meta_info


def _write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    tmp_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp_path, path)


def _write_jsonl_atomic(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    body = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    tmp_path.write_text(body, encoding="utf-8")
    os.replace(tmp_path, path)


def ingest_corpus(
    sources_path: str | Path | None = None,
    corpus_path: str | Path | None = None,
    manifest_path: str | Path | None = None,
    raw_dir: str | Path | None = None,
    *,
    fetch: bool | None = None,
    target_words: int = 200,
    overlap_words: int = 30,
    timeout: int = 20,
) -> dict[str, Any]:
    """Ingest PDF/HTML clinical sources into ``knowledge.jsonl`` and ``corpus_manifest.json``.

    Parameters
    ----------
    fetch:
        ``True`` forces HTTP download from each source URL; ``False`` disables
        network requests (local files only); ``None`` (default) downloads only
        when the configured ``local_path`` is missing or empty.
    """

    sources_file = (
        Path(sources_path) if sources_path is not None else Path(settings.corpus_sources_path)
    )
    out_corpus = Path(corpus_path) if corpus_path is not None else Path(settings.corpus_path)
    out_manifest = (
        Path(manifest_path) if manifest_path is not None else Path(settings.corpus_manifest_path)
    )
    custom_raw_dir = raw_dir is not None
    resolved_raw_dir = Path(raw_dir) if raw_dir is not None else Path(settings.raw_corpus_dir)

    config = load_sources(sources_file)
    corpus_version = str(
        config.get("corpus_version")
        or f"candidate-{datetime.now(timezone.utc).strftime('%Y%m%d')}"
    )
    default_review_status = str(config.get("review_status") or "pending_review")

    all_chunks: list[dict[str, Any]] = []
    manifest_sources: list[dict[str, Any]] = []
    warnings: list[str] = []
    indexed_doc_ids: set[str] = set()

    for source in config.get("sources", []):
        if not isinstance(source, dict):
            continue
        doc_id = str(source.get("doc_id") or "").strip()
        if not doc_id:
            warnings.append("INVALID_SOURCE:missing_doc_id")
            continue

        source_type = _infer_source_type(source)
        local_path = _resolve_local_path(
            source, resolved_raw_dir, custom_raw_dir=custom_raw_dir
        )
        title = str(source.get("title") or "")
        publisher = str(source.get("publisher") or "")
        url = str(source.get("url") or "")
        version = str(source.get("version") or "")
        source_date = str(source.get("date") or "unverified")
        license_perm = str(source.get("license") or "")
        review_status = str(source.get("review_status") or default_review_status)

        fetch_meta: dict[str, Any] = {
            "http_status": None,
            "fetched_at": None,
            "last_modified": None,
            "error": None,
        }

        needs_fetch = fetch is True or (
            fetch is None and (not local_path.exists() or local_path.stat().st_size == 0)
        )
        if needs_fetch:
            logger.info("Fetching %s from %s -> %s", doc_id, url, local_path)
            fetch_meta = fetch_source(source, local_path, timeout=timeout)
            if fetch_meta["status"] != "fetched":
                err_msg = fetch_meta.get("error") or "unknown fetch error"
                warnings.append(f"FETCH_FAILED:{doc_id}:{err_msg}")
                logger.warning("Failed to fetch %s (%s): %s", doc_id, url, err_msg)
                manifest_sources.append(
                    {
                        "doc_id": doc_id,
                        "title": title,
                        "publisher": publisher,
                        "url": url,
                        "version": version,
                        "date": source_date,
                        "license": license_perm,
                        "review_status": review_status,
                        "local_path": str(local_path),
                        "source_type": source_type,
                        "status": "fetch_failed",
                        "chunk_count": 0,
                        "http_status": fetch_meta.get("http_status"),
                        "fetched_at": fetch_meta.get("fetched_at"),
                        "last_modified": fetch_meta.get("last_modified"),
                        "error": err_msg,
                    }
                )
                continue

        if not local_path.exists() or local_path.stat().st_size == 0:
            err_msg = f"Local source file missing or empty: {local_path}"
            warnings.append(f"MISSING_LOCAL:{doc_id}:{local_path}")
            logger.warning(err_msg)
            manifest_sources.append(
                {
                    "doc_id": doc_id,
                    "title": title,
                    "publisher": publisher,
                    "url": url,
                    "version": version,
                    "date": source_date,
                    "license": license_perm,
                    "review_status": review_status,
                    "local_path": str(local_path),
                    "source_type": source_type,
                    "status": "missing_local",
                    "chunk_count": 0,
                    "http_status": fetch_meta.get("http_status"),
                    "fetched_at": fetch_meta.get("fetched_at"),
                    "last_modified": fetch_meta.get("last_modified"),
                    "error": err_msg,
                }
            )
            continue

        extracted_meta: dict[str, str] = {}
        try:
            if source_type == "pdf":
                sections = extract_pdf_sections(local_path)
            else:
                sections, extracted_meta = extract_html_sections(local_path)
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            warnings.append(f"EXTRACTION_FAILED:{doc_id}:{err_msg}")
            logger.error("Extraction failed for %s (%s): %s", doc_id, local_path, err_msg)
            manifest_sources.append(
                {
                    "doc_id": doc_id,
                    "title": title,
                    "publisher": publisher,
                    "url": url,
                    "version": version,
                    "date": source_date,
                    "license": license_perm,
                    "review_status": review_status,
                    "local_path": str(local_path),
                    "source_type": source_type,
                    "status": "extraction_failed",
                    "chunk_count": 0,
                    "http_status": fetch_meta.get("http_status"),
                    "fetched_at": fetch_meta.get("fetched_at"),
                    "last_modified": fetch_meta.get("last_modified"),
                    "error": err_msg,
                }
            )
            continue

        resolved_date = source_date
        if resolved_date in {"", "unverified"}:
            resolved_date = (
                extracted_meta.get("date")
                or fetch_meta.get("last_modified")
                or "unverified"
            )

        effective_source = dict(source)
        effective_source["date"] = resolved_date
        effective_source["review_status"] = review_status
        effective_source["url_or_path"] = url or str(local_path)

        doc_chunks: list[dict[str, Any]] = []
        next_chunk_by_page: dict[int, int] = {}
        for page_num, section_name, section_text in sections:
            start_idx = next_chunk_by_page.get(page_num, 1)
            page_chunks = chunk_text(
                section_text,
                doc_id=doc_id,
                page=page_num,
                section=section_name,
                target_words=target_words,
                overlap_words=overlap_words,
                source=effective_source,
                start_chunk_index=start_idx,
            )
            next_chunk_by_page[page_num] = start_idx + len(page_chunks)
            doc_chunks.extend(page_chunks)

        if not doc_chunks:
            warnings.append(f"EMPTY_EXTRACTION:{doc_id}")
            status_label = "empty_extraction"
        else:
            indexed_doc_ids.add(doc_id)
            all_chunks.extend(doc_chunks)
            status_label = "indexed"

        manifest_sources.append(
            {
                "doc_id": doc_id,
                "title": title,
                "publisher": publisher,
                "url": url,
                "version": version,
                "date": resolved_date,
                "license": license_perm,
                "review_status": review_status,
                "local_path": str(local_path),
                "source_type": source_type,
                "status": status_label,
                "chunk_count": len(doc_chunks),
                "http_status": fetch_meta.get("http_status"),
                "fetched_at": fetch_meta.get("fetched_at"),
                "last_modified": fetch_meta.get("last_modified"),
                "error": fetch_meta.get("error"),
            }
        )

    _write_jsonl_atomic(out_corpus, all_chunks)
    corpus_hash = "sha256:" + hashlib.sha256(out_corpus.read_bytes()).hexdigest()

    if not all_chunks and "NO_SOURCES" not in warnings:
        warnings.insert(0, "NO_SOURCES")

    manifest: dict[str, Any] = {
        "corpus_version": corpus_version,
        "built_at": _now_iso(),
        "corpus_hash": corpus_hash,
        "chunk_count": len(all_chunks),
        "document_count": len(indexed_doc_ids),
        "embedding_model": settings.embedding_model,
        "review_status": default_review_status,
        "sources": manifest_sources,
        "warnings": warnings,
    }
    _write_json_atomic(out_manifest, manifest)

    logger.info(
        "Ingestion complete: %d chunks from %d/%d sources (hash=%s, warnings=%d)",
        len(all_chunks),
        len(indexed_doc_ids),
        len(manifest_sources),
        corpus_hash,
        len(warnings),
    )
    return manifest


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build SKIN-FUSE Net clinical RAG corpus from approved/candidate sources."
    )
    parser.add_argument(
        "--sources",
        type=Path,
        default=settings.corpus_sources_path,
        help="Path to sources.json manifest.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=settings.corpus_path,
        help="Output path for knowledge.jsonl.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=settings.corpus_manifest_path,
        help="Output path for corpus_manifest.json.",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=None,
        help="Optional override directory for downloaded raw source files.",
    )
    fetch_group = parser.add_mutually_exclusive_group()
    fetch_group.add_argument(
        "--fetch",
        action="store_true",
        help="Force HTTP download of source URLs into data/raw/.",
    )
    fetch_group.add_argument(
        "--no-fetch",
        action="store_true",
        help="Disable HTTP fetching and use only existing local raw files.",
    )
    parser.add_argument("--target-words", type=int, default=200)
    parser.add_argument("--overlap-words", type=int, default=30)
    parser.add_argument("--timeout", type=int, default=20)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.fetch:
        fetch_mode: bool | None = True
    elif args.no_fetch:
        fetch_mode = False
    else:
        fetch_mode = None

    manifest = ingest_corpus(
        sources_path=args.sources,
        corpus_path=args.output,
        manifest_path=args.manifest,
        raw_dir=args.raw_dir,
        fetch=fetch_mode,
        target_words=args.target_words,
        overlap_words=args.overlap_words,
        timeout=args.timeout,
    )
    status = "OK" if manifest["chunk_count"] > 0 else "BLOCKED"
    summary = {
        "status": status,
        "corpus_version": manifest["corpus_version"],
        "corpus_hash": manifest["corpus_hash"],
        "chunk_count": manifest["chunk_count"],
        "document_count": manifest["document_count"],
        "review_status": manifest["review_status"],
        "warnings": manifest["warnings"],
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
