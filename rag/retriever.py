"""Cosine top-k retrieval over the SKIN-FUSE Net clinical corpus (Agent 5).

``Retriever`` consumes an :class:`rag.embedding_store.EmbeddingStore`, encodes
the query with the same model, and ranks chunks by exact cosine similarity
(normalised dot product).

Safety posture:

* If the corpus is missing/empty, retrieval **abstains** with ``NO_CORPUS``.
* If no passage clears the threshold, retrieval abstains with
  ``NO_HITS_ABOVE_THRESHOLD``. No passage is ever invented.
* ``score`` is a similarity/retrieval score. It is **not** medical confidence.
* Every query is logged (best effort) through
  :mod:`rag.retrieval_logger`; logging failures never break retrieval.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from core import ValidationError, get_logger, settings
from rag.embedding_store import EmbeddingStore

logger = get_logger("rag.retriever")

WARN_NO_CORPUS = "NO_CORPUS"
WARN_NO_HITS = "NO_HITS_ABOVE_THRESHOLD"
WARN_EMPTY_QUERY = "EMPTY_QUERY"
WARN_EMBEDDING_UNAVAILABLE = "EMBEDDING_MODEL_UNAVAILABLE"
WARN_QUERY_ENCODING_FAILED = "QUERY_ENCODING_FAILED"
WARN_LOG_FAILED = "RETRIEVAL_LOG_FAILED"


@dataclass
class RetrievalHit:
    """One retrieved corpus chunk with its similarity score."""

    chunk_id: str
    doc_id: str
    score: float
    text: str
    page: int | None
    section: str | None
    source_title: str
    url_or_path: str
    review_status: str

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable representation."""
        return asdict(self)


@dataclass
class RetrievalResult:
    """Full, auditable result of one retrieval call."""

    query: str
    top_k: int
    threshold: float
    abstained_retrieval: bool
    corpus_hash: str
    passages: list[RetrievalHit]
    trace_id: str
    latency_ms: float
    embedding_model: str
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable representation (nested hits included)."""
        return asdict(self)

    @property
    def top_score(self) -> float | None:
        """Highest similarity score, or ``None`` when nothing was retrieved."""
        return self.passages[0].score if self.passages else None


class Retriever:
    """Rank corpus chunks for a clinical question.

    Parameters
    ----------
    store:
        Pre-built (or lazy) :class:`EmbeddingStore`. A default store is
        created on first use when omitted.
    log_to_file:
        Append every result to ``logs/retrieval/<UTC date>.jsonl``.
    log_dir:
        Override the retrieval log directory (defaults to
        ``settings.retrieval_log_dir``).
    """

    def __init__(
        self,
        store: EmbeddingStore | None = None,
        *,
        log_to_file: bool = True,
        log_dir: str | Path | None = None,
    ) -> None:
        self._store = store
        self.log_to_file = bool(log_to_file)
        self.log_dir = Path(log_dir) if log_dir is not None else None

    @property
    def store(self) -> EmbeddingStore:
        """The backing store, created lazily on first access."""
        if self._store is None:
            self._store = EmbeddingStore()
        return self._store

    def retrieve(
        self,
        query: str,
        *,
        top_k: int | None = None,
        threshold: float | None = None,
    ) -> RetrievalResult:
        """Return the top matching passages for *query*.

        ``top_k`` defaults to ``settings.top_k`` (4) and ``threshold`` to
        ``settings.similarity_threshold`` (0.35). Passages scoring below the
        threshold are excluded; when none remain the result abstains.
        """

        started = time.perf_counter()
        top_k = settings.top_k if top_k is None else top_k
        threshold = (
            settings.similarity_threshold if threshold is None else threshold
        )
        self._validate(query, top_k, threshold)

        query_text = query.strip()
        warnings: list[str] = []
        store = self.store
        passages: list[RetrievalHit] = []

        try:
            store.ensure_built()
        except Exception as exc:  # defensive: build should degrade, not raise
            logger.error("Embedding store build failed: %s", exc)
            warnings.append(WARN_EMBEDDING_UNAVAILABLE)

        for warning in store.warnings:
            _add_warning(warnings, warning)

        if not query_text:
            _add_warning(warnings, WARN_EMPTY_QUERY)
        elif store.corpus_size == 0:
            _add_warning(warnings, WARN_NO_CORPUS)
        elif store.size == 0:
            # Corpus exists but could not be embedded (e.g. model unavailable).
            _add_warning(warnings, WARN_EMBEDDING_UNAVAILABLE)
        else:
            try:
                query_vector = store.encode_query(query_text)
                scores = np.asarray(store.embeddings @ query_vector, dtype=np.float64)
                scores = np.nan_to_num(scores, nan=-1.0, posinf=1.0, neginf=-1.0)
                passages = self._rank(store, scores, top_k, threshold)
            except Exception as exc:
                logger.error("Query encoding/search failed: %s", exc)
                _add_warning(warnings, WARN_QUERY_ENCODING_FAILED)
                if store.size == 0:
                    _add_warning(warnings, WARN_EMBEDDING_UNAVAILABLE)
                passages = []

        abstained = not passages
        if abstained and query_text and store.corpus_size > 0:
            if store.size > 0:
                _add_warning(warnings, WARN_NO_HITS)
            # size == 0 already carries EMBEDDING_MODEL_UNAVAILABLE

        latency_ms = round((time.perf_counter() - started) * 1000.0, 3)
        result = RetrievalResult(
            query=query_text,
            top_k=int(top_k),
            threshold=float(threshold),
            abstained_retrieval=abstained,
            corpus_hash=store.corpus_hash,
            passages=passages,
            trace_id=str(uuid.uuid4()),
            latency_ms=latency_ms,
            embedding_model=store.model_name,
            warnings=_dedupe(warnings),
        )

        if self.log_to_file:
            self._log(result)

        return result

    # ----------------------------------------------------------------- helpers
    def _rank(
        self,
        store: EmbeddingStore,
        scores: np.ndarray,
        top_k: int,
        threshold: float,
    ) -> list[RetrievalHit]:
        chunk_ids = store.chunk_ids
        records = store.records
        if scores.shape[0] != len(chunk_ids) or len(records) != len(chunk_ids):
            raise ValueError("embedding matrix and chunk metadata are misaligned")

        # Deterministic ordering: score descending, then chunk ID ascending.
        order = sorted(
            range(len(chunk_ids)),
            key=lambda row: (-float(scores[row]), chunk_ids[row]),
        )

        hits: list[RetrievalHit] = []
        for row in order:
            score = float(scores[row])
            if score < threshold:
                break
            hits.append(_make_hit(records[row], score))
            if len(hits) >= top_k:
                break
        return hits

    def _log(self, result: RetrievalResult) -> None:
        try:
            from rag.retrieval_logger import log_retrieval

            path = log_retrieval(result, log_dir=self.log_dir)
        except Exception as exc:  # logging must never break retrieval
            logger.warning("Retrieval logging failed: %s", exc)
            path = ""
        if not path:
            _add_warning(result.warnings, WARN_LOG_FAILED)

    @staticmethod
    def _validate(query: Any, top_k: Any, threshold: Any) -> None:
        if not isinstance(query, str):
            raise ValidationError("query must be a string")
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
            raise ValidationError(f"top_k must be a positive integer, got {top_k!r}")
        if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
            raise ValidationError(f"threshold must be a number, got {threshold!r}")
        if not np.isfinite(float(threshold)):
            raise ValidationError("threshold must be finite")


def _make_hit(record: dict[str, Any], score: float) -> RetrievalHit:
    page = record.get("page")
    if isinstance(page, bool) or not isinstance(page, (int, float)):
        page = None
    else:
        page = int(page)

    section = record.get("section")
    section = str(section) if isinstance(section, str) and section.strip() else None

    review_status = record.get("review_status")
    review_status = (
        str(review_status)
        if isinstance(review_status, str) and review_status.strip()
        else "unknown"
    )

    source_title = record.get("source_title")
    url_or_path = record.get("url_or_path")

    return RetrievalHit(
        chunk_id=str(record["chunk_id"]),
        doc_id=str(record["doc_id"]),
        score=round(float(score), 6),
        text=str(record["text"]),
        page=page,
        section=section,
        source_title=str(source_title) if source_title is not None else "",
        url_or_path=str(url_or_path) if url_or_path is not None else "",
        review_status=review_status,
    )


def _add_warning(warnings: list[str], code: str) -> None:
    if code not in warnings:
        warnings.append(code)


def _dedupe(warnings: list[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for warning in warnings:
        if warning not in seen:
            seen.add(warning)
            ordered.append(warning)
    return ordered


__all__ = [
    "RetrievalHit",
    "RetrievalResult",
    "Retriever",
    "WARN_NO_CORPUS",
    "WARN_NO_HITS",
]
