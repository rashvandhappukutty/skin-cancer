"""Retrieval trace logging for SKIN-FUSE Net (Agent 5).

Two artefacts:

* :func:`log_retrieval` — appends one compact JSON line per query to
  ``logs/retrieval/<UTC date>.jsonl`` for audit and evaluation.
* :func:`export_trace` — writes a human-readable JSON trace (full passages and
  prompt-ready evidence fields) for the UI download button and manual review.

Appends use a single ``O_APPEND`` write of one UTF-8 line, so concurrent
threads/processes do not interleave partial records. A missing log directory is
created on demand; logging failures never propagate to retrieval.
"""

from __future__ import annotations

import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from core import get_logger, settings

logger = get_logger("rag.retrieval_logger")

#: Serialises appends from threads in this process; ``_lock_fd`` adds the
#: cross-process guarantee.
_APPEND_LOCK = threading.Lock()

_SCORE_NOTE = (
    "cosine similarity retrieval score (0-1 for normalised embeddings); "
    "NOT medical confidence and NOT a diagnosis"
)


def _now_utc() -> datetime:
    return datetime.now(timezone.utc)


def _field(result: Any, name: str, default: Any = None) -> Any:
    """Read a field from a dataclass result or a plain mapping."""

    if isinstance(result, Mapping):
        return result.get(name, default)
    return getattr(result, name, default)


def _hit_dict(hit: Any, *, include_text: bool = True) -> dict[str, Any]:
    if isinstance(hit, Mapping):
        data = dict(hit)
    else:
        data = {
            "chunk_id": getattr(hit, "chunk_id", ""),
            "doc_id": getattr(hit, "doc_id", ""),
            "score": getattr(hit, "score", 0.0),
            "text": getattr(hit, "text", ""),
            "page": getattr(hit, "page", None),
            "section": getattr(hit, "section", None),
            "source_title": getattr(hit, "source_title", ""),
            "url_or_path": getattr(hit, "url_or_path", ""),
            "review_status": getattr(hit, "review_status", ""),
        }
    data["score"] = round(float(data.get("score") or 0.0), 6)
    if not include_text:
        data.pop("text", None)
    return data


def log_retrieval(
    result: Any,
    *,
    extra: dict[str, Any] | None = None,
    log_dir: str | Path | None = None,
) -> str:
    """Append one JSON line for *result* and return the log file path.

    Parameters
    ----------
    result:
        A ``RetrievalResult`` (a mapping with the same keys is also accepted).
    extra:
        Optional caller context (e.g. ``{"mode": "rag_on"}``). Stored under
        the ``extra`` key so core fields cannot be overwritten.
    log_dir:
        Override for the default ``settings.retrieval_log_dir``.

    Returns
    -------
    str
        Absolute path of the log file, or ``""`` if logging failed.
    """

    now = _now_utc()
    base_dir = Path(log_dir) if log_dir is not None else Path(settings.retrieval_log_dir)
    target = base_dir / f"{now.date().isoformat()}.jsonl"

    ranked = [
        _hit_dict(hit, include_text=True) for hit in (_field(result, "passages", []) or [])
    ]
    payload: dict[str, Any] = {
        "timestamp": now.isoformat(),
        "trace_id": _field(result, "trace_id", ""),
        "query": _field(result, "query", ""),
        "top_k": _field(result, "top_k", None),
        "threshold": _field(result, "threshold", None),
        "corpus_hash": _field(result, "corpus_hash", ""),
        "embedding_model": _field(result, "embedding_model", ""),
        "latency_ms": _field(result, "latency_ms", None),
        "abstained_retrieval": bool(_field(result, "abstained_retrieval", True)),
        "passage_count": len(ranked),
        "ranked_passages": ranked,
        "warnings": list(_field(result, "warnings", []) or []),
        "extra": dict(extra) if extra else {},
    }

    line = json.dumps(payload, ensure_ascii=False, default=str) + "\n"
    try:
        base_dir.mkdir(parents=True, exist_ok=True)
        _append_line(target, line)
    except OSError as exc:
        logger.warning("Could not write retrieval log %s: %s", target, exc)
        return ""

    return str(target.resolve())


def export_trace(
    result: Any,
    path: str | Path,
    *,
    extra: dict[str, Any] | None = None,
) -> str:
    """Write a pretty JSON trace for *result* and return its absolute path.

    If *path* is an existing directory, the file is named
    ``trace_<trace_id>.json`` inside it. Parent directories are created.
    """

    now = _now_utc()
    target = Path(path)
    if target.is_dir():
        trace_id = str(_field(result, "trace_id", "") or "unknown")
        target = target / f"trace_{trace_id}.json"

    passages = [_hit_dict(hit, include_text=True) for hit in (_field(result, "passages", []) or [])]
    evidence_for_prompt = [
        {
            "chunk_id": hit["chunk_id"],
            "doc_id": hit["doc_id"],
            "source_title": hit["source_title"],
            "page": hit["page"],
            "section": hit["section"],
            "url_or_path": hit["url_or_path"],
            "review_status": hit["review_status"],
            "score": hit["score"],
            "text": hit["text"],
        }
        for hit in passages
    ]

    abstained = bool(_field(result, "abstained_retrieval", True))
    payload: dict[str, Any] = {
        "trace_type": "skinfuse_retrieval_trace",
        "trace_id": _field(result, "trace_id", ""),
        "timestamp_utc": now.isoformat(),
        "query": _field(result, "query", ""),
        "top_k": _field(result, "top_k", None),
        "threshold": _field(result, "threshold", None),
        "abstained_retrieval": abstained,
        "abstention_note": (
            "No corpus passage cleared the similarity threshold; the assistant "
            "must say the evidence is insufficient."
            if abstained
            else None
        ),
        "corpus_hash": _field(result, "corpus_hash", ""),
        "embedding_model": _field(result, "embedding_model", ""),
        "latency_ms": _field(result, "latency_ms", None),
        "score_semantics": _SCORE_NOTE,
        "warnings": list(_field(result, "warnings", []) or []),
        "passages": passages,
        "evidence_for_prompt": evidence_for_prompt,
        "safety_note": (
            "Research prototype. Retrieved passages are candidate evidence with "
            "the recorded review status; they are not a clinical diagnosis."
        ),
        "extra": dict(extra) if extra else {},
    }

    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2, default=str)
            handle.write("\n")
    except OSError as exc:
        logger.error("Could not export retrieval trace %s: %s", target, exc)
        raise

    return str(target.resolve())


def _append_line(path: Path, line: str) -> None:
    """Append one UTF-8 line under a thread lock and an OS-level file lock.

    Every record is written with a single ``write`` in append mode, so the
    payload is not interleaved with other writers. The byte-range/file lock
    additionally serialises separate processes writing the same daily file.
    """

    data = line.encode("utf-8")
    flags = os.O_APPEND | os.O_CREAT | os.O_WRONLY
    with _APPEND_LOCK:
        descriptor = os.open(path, flags, 0o644)
        try:
            locked = _lock_fd(descriptor)
            try:
                os.write(descriptor, data)
            finally:
                if locked:
                    _unlock_fd(descriptor)
        finally:
            os.close(descriptor)


def _lock_fd(descriptor: int) -> bool:
    """Take an exclusive lock on the file; return False if unsupported."""

    try:
        if os.name == "nt":
            import msvcrt

            os.lseek(descriptor, 0, os.SEEK_SET)
            msvcrt.locking(descriptor, msvcrt.LK_LOCK, 1)
        else:  # pragma: no cover - exercised on POSIX CI only
            import fcntl

            fcntl.flock(descriptor, fcntl.LOCK_EX)
        return True
    except OSError as exc:  # e.g. unsupported filesystem: still append once
        logger.warning("Could not lock retrieval log file: %s", exc)
        return False


def _unlock_fd(descriptor: int) -> None:
    try:
        if os.name == "nt":
            import msvcrt

            os.lseek(descriptor, 0, os.SEEK_SET)
            msvcrt.locking(descriptor, msvcrt.LK_UNLCK, 1)
        else:  # pragma: no cover - exercised on POSIX CI only
            import fcntl

            fcntl.flock(descriptor, fcntl.LOCK_UN)
    except OSError as exc:  # pragma: no cover - closing the fd also releases it
        logger.warning("Could not unlock retrieval log file: %s", exc)


__all__ = ["log_retrieval", "export_trace"]
