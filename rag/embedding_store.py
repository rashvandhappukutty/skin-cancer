"""Dense embedding index for the SKIN-FUSE Net clinical corpus (Agent 5).

The store reads ``data/knowledge.jsonl`` (owned by Agent 4), validates the
required provenance fields, hashes the corpus content and encodes the chunk
texts with a sentence-transformers model (``all-MiniLM-L6-v2`` by default).
Vectors are L2-normalised so cosine similarity is an exact dot product.

Design rules:

* The corpus is the source of truth. Embeddings are cached in
  ``data/embeddings.npz`` and are reused **only** when both the corpus SHA-256
  and the embedding model name match. Any corpus edit invalidates the cache.
* A missing or empty corpus is a valid state: ``size == 0`` and
  ``warnings == ["NO_CORPUS"]``. Nothing is fabricated and nothing raises.
* ``sentence_transformers`` is imported lazily so that importing this module
  is fast and does not trigger a model download.
* An ``encoder`` may be injected (tests, offline environments). It only needs
  ``encode(texts, normalize_embeddings=True)`` and, ideally,
  ``get_sentence_embedding_dimension()`` or ``get_sentence_embedding_dimension``.

Similarity scores produced downstream are retrieval scores, not medical
confidence.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from pathlib import Path
from typing import Any, Protocol, Sequence, runtime_checkable

import numpy as np

from core import get_logger, settings

logger = get_logger("rag.embedding_store")

#: Fields every corpus record must carry to be indexable.
REQUIRED_FIELDS: tuple[str, ...] = ("chunk_id", "doc_id", "text")

#: Prefix used for corpus hashes (matches ``data/corpus_manifest.json``).
HASH_PREFIX = "sha256:"

#: Warning codes emitted by this module.
WARN_NO_CORPUS = "NO_CORPUS"
WARN_INVALID_RECORD = "INVALID_RECORD"
WARN_DUPLICATE_CHUNK_ID = "DUPLICATE_CHUNK_ID"
WARN_CACHE_MISMATCH = "CACHE_MISMATCH_REBUILT"
WARN_CACHE_INVALID = "CACHE_INVALID_REBUILT"
WARN_EMBEDDING_UNAVAILABLE = "EMBEDDING_MODEL_UNAVAILABLE"

_CACHE_KEYS = ("embeddings", "chunk_ids", "corpus_hash", "model_name")


@runtime_checkable
class Encoder(Protocol):
    """Minimal protocol accepted by :class:`EmbeddingStore`."""

    def encode(self, sentences: Sequence[str], **kwargs: Any) -> Any: ...


def compute_corpus_hash(records: Sequence[dict[str, Any]]) -> str:
    """Return the canonical ``sha256:...`` hash of *records*.

    The hash covers the sorted ``(chunk_id, text)`` pairs only. File order,
    optional metadata and whitespace in the JSON container therefore do not
    change the hash, while any edit to a chunk ID or its text does.
    """

    pairs = [
        [str(record.get("chunk_id", "")), str(record.get("text", ""))]
        for record in records
    ]
    pairs.sort(key=lambda pair: (pair[0], pair[1]))
    blob = json.dumps(pairs, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return HASH_PREFIX + hashlib.sha256(blob).hexdigest()


class SentenceTransformerEncoder:
    """Thin lazy wrapper around ``SentenceTransformer``.

    The heavy import (and any first-use model download) happens on the first
    ``encode`` call, never at module import time.
    """

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self._model: Any | None = None
        self._lock = threading.Lock()

    def _load(self) -> Any:
        if self._model is None:
            with self._lock:
                if self._model is None:
                    from sentence_transformers import SentenceTransformer

                    logger.info("Loading embedding model %s", self.model_name)
                    self._model = SentenceTransformer(self.model_name)
        return self._model

    def encode(self, sentences: Sequence[str], **kwargs: Any) -> np.ndarray:
        model = self._load()
        kwargs.setdefault("normalize_embeddings", True)
        kwargs.setdefault("convert_to_numpy", True)
        return model.encode(list(sentences), **kwargs)

    def get_sentence_embedding_dimension(self) -> int | None:
        try:
            model = self._load()
            for attribute in ("get_embedding_dimension", "get_sentence_embedding_dimension"):
                getter = getattr(model, attribute, None)
                if callable(getter):
                    return int(getter())
            return None
        except Exception:  # pragma: no cover - defensive, model-specific
            return None


class EmbeddingStore:
    """In-memory embedding index backed by ``data/knowledge.jsonl``.

    Parameters
    ----------
    corpus_path:
        Path to the JSONL corpus. Defaults to ``settings.corpus_path``.
    cache_path:
        Path to the ``.npz`` embedding cache. Defaults to
        ``settings.embeddings_cache_path``.
    model_name:
        Sentence-transformers model name. Defaults to
        ``settings.embedding_model``.
    encoder:
        Optional injected encoder (tests/offline). When omitted, a
        :class:`SentenceTransformerEncoder` is created lazily.
    """

    def __init__(
        self,
        corpus_path: str | Path | None = None,
        cache_path: str | Path | None = None,
        model_name: str | None = None,
        *,
        encoder: Encoder | None = None,
    ) -> None:
        self.corpus_path = Path(corpus_path) if corpus_path else Path(settings.corpus_path)
        self.cache_path = self._resolve_cache_path(
            cache_path if cache_path is not None else settings.embeddings_cache_path
        )
        self.model_name = model_name or settings.embedding_model
        self._encoder: Encoder | None = encoder
        self._owns_encoder = encoder is None

        self._records: list[dict[str, Any]] = []
        self._embeddings: np.ndarray = np.zeros((0, 0), dtype=np.float32)
        self._chunk_ids: list[str] = []
        self._chunk_id_to_row: dict[str, int] = {}
        self._corpus_hash: str = compute_corpus_hash([])
        self._warnings: list[str] = []
        self._error: str | None = None
        self._built = False
        self._lock = threading.RLock()

    # ------------------------------------------------------------------ setup
    @staticmethod
    def _resolve_cache_path(cache_path: str | Path) -> Path:
        path = Path(cache_path)
        if path.suffix.lower() != ".npz":
            path = Path(str(path) + ".npz")
        return path

    # ------------------------------------------------------------------ public
    @property
    def corpus_hash(self) -> str:
        """Canonical SHA-256 hash of the indexed corpus content."""
        return self._corpus_hash

    @property
    def size(self) -> int:
        """Number of embedded chunks currently searchable (0 when empty)."""
        return int(self._embeddings.shape[0]) if self._embeddings.ndim == 2 else 0

    @property
    def corpus_size(self) -> int:
        """Number of valid corpus records loaded, embedded or not."""
        return len(self._records)

    @property
    def dimension(self) -> int:
        """Embedding dimension (0 when the index is empty)."""
        return int(self._embeddings.shape[1]) if self.size else 0

    @property
    def warnings(self) -> list[str]:
        """Warning codes collected during the last build."""
        return list(self._warnings)

    @property
    def error(self) -> str | None:
        """Last non-fatal encoder/cache error message, if any."""
        return self._error

    @property
    def records(self) -> list[dict[str, Any]]:
        """Corpus records in corpus-file order (copy of the list)."""
        return list(self._records)

    @property
    def embeddings(self) -> np.ndarray:
        """Read-only view of the ``(n_chunks, dimension)`` float32 matrix."""
        return self._embeddings

    @property
    def chunk_ids(self) -> list[str]:
        """Chunk IDs aligned row-by-row with :attr:`embeddings`."""
        return list(self._chunk_ids)

    def build(self, force: bool = False) -> "EmbeddingStore":
        """Load the corpus and (re)build the embedding index.

        Reuses the cached matrix when the corpus hash and model name match and
        ``force`` is false. Never raises for a missing/empty corpus.
        """

        with self._lock:
            self._warnings = []
            self._error = None
            records, warnings = self._load_corpus()
            self._warnings.extend(warnings)

            if not records:
                self._reset_index()
                self._records = []
                self._corpus_hash = compute_corpus_hash([])
                if WARN_NO_CORPUS not in self._warnings:
                    self._warnings.append(WARN_NO_CORPUS)
                self._built = True
                logger.info("No corpus at %s; store is empty", self.corpus_path)
                return self

            corpus_hash = compute_corpus_hash(records)
            self._records = records
            self._chunk_ids = [str(record["chunk_id"]) for record in records]
            self._corpus_hash = corpus_hash

            if not force:
                cached = self._try_load_cache(corpus_hash)
                if cached is not None:
                    self._set_index(cached[0], cached[1])
                    self._built = True
                    logger.info(
                        "Reused embedding cache %s (%d chunks)", self.cache_path, self.size
                    )
                    return self

            embeddings = self._embed_records(records)
            if embeddings is None:
                self._reset_index()
                self._built = True
                return self

            self._set_index(embeddings, self._chunk_ids)
            self._write_cache(corpus_hash)
            self._built = True
            logger.info(
                "Built embedding index for %d chunks (dim=%d, model=%s)",
                self.size,
                self.dimension,
                self.model_name,
            )
            return self

    def ensure_built(self) -> "EmbeddingStore":
        """Build on first use (callers do not have to remember to call build)."""
        if not self._built:
            self.build()
        return self

    def encode_query(self, query: str) -> np.ndarray:
        """Encode *query* as a normalised 1-D float32 vector.

        Raises :class:`core.errors.RetrievalError` when the encoder is
        unavailable; callers should abstain rather than invent a vector.
        """

        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")

        encoder = self._get_encoder()
        if encoder is None:
            raise RuntimeError(self._error or "embedding encoder is unavailable")

        vector = self._encode_texts(encoder, [query])[0]
        return vector

    # ----------------------------------------------------------------- helpers
    def _reset_index(self) -> None:
        self._embeddings = np.zeros((0, 0), dtype=np.float32)
        self._chunk_ids = []
        self._chunk_id_to_row = {}

    def _set_index(self, embeddings: np.ndarray, chunk_ids: Sequence[str]) -> None:
        matrix = np.ascontiguousarray(embeddings, dtype=np.float32)
        self._embeddings = matrix
        self._chunk_ids = [str(chunk_id) for chunk_id in chunk_ids]
        self._chunk_id_to_row = {
            chunk_id: row for row, chunk_id in enumerate(self._chunk_ids)
        }

    def _get_encoder(self) -> Encoder | None:
        if self._encoder is None:
            self._encoder = SentenceTransformerEncoder(self.model_name)
        return self._encoder

    def _embed_records(self, records: Sequence[dict[str, Any]]) -> np.ndarray | None:
        encoder = self._get_encoder()
        texts = [str(record["text"]) for record in records]
        try:
            matrix = self._encode_texts(encoder, texts)
        except Exception as exc:  # offline / model unavailable: abstain, never fake
            self._error = f"{type(exc).__name__}: {exc}"
            if WARN_EMBEDDING_UNAVAILABLE not in self._warnings:
                self._warnings.append(WARN_EMBEDDING_UNAVAILABLE)
            logger.error("Embedding model unavailable: %s", self._error)
            return None

        expected_dim = self._encoder_dimension(encoder)
        if matrix.shape[0] != len(texts) or matrix.ndim != 2:
            self._error = (
                f"encoder returned shape {matrix.shape} for {len(texts)} texts"
            )
            if WARN_EMBEDDING_UNAVAILABLE not in self._warnings:
                self._warnings.append(WARN_EMBEDDING_UNAVAILABLE)
            logger.error("Invalid embedding matrix: %s", self._error)
            return None
        if expected_dim is not None and matrix.shape[1] != expected_dim:
            self._error = (
                f"encoder returned dimension {matrix.shape[1]}, "
                f"expected {expected_dim}"
            )
            if WARN_EMBEDDING_UNAVAILABLE not in self._warnings:
                self._warnings.append(WARN_EMBEDDING_UNAVAILABLE)
            logger.error("Dimension mismatch: %s", self._error)
            return None
        return matrix

    @staticmethod
    def _encoder_dimension(encoder: Encoder) -> int | None:
        for attribute in (
            "get_embedding_dimension",
            "get_sentence_embedding_dimension",
            "get_sentence_embedding_dimensions",
        ):
            getter = getattr(encoder, attribute, None)
            if callable(getter):
                try:
                    value = getter()
                    if value:
                        return int(value)
                except Exception:  # pragma: no cover - optional capability
                    return None
        value = getattr(encoder, "dimension", None)
        try:
            return int(value) if value else None
        except (TypeError, ValueError):  # pragma: no cover - optional capability
            return None

    @staticmethod
    def _encode_texts(encoder: Encoder, texts: Sequence[str]) -> np.ndarray:
        """Encode and defensively L2-normalise a batch of texts."""

        try:
            raw = encoder.encode(list(texts), normalize_embeddings=True)
        except TypeError:  # encoder without the keyword; normalise ourselves
            raw = encoder.encode(list(texts))

        matrix = np.asarray(raw, dtype=np.float32)
        if matrix.ndim == 1:  # single text encoded to a flat vector
            matrix = matrix.reshape(1, -1)
        return _l2_normalise(matrix)

    # ------------------------------------------------------------------ corpus
    def _load_corpus(self) -> tuple[list[dict[str, Any]], list[str]]:
        warnings: list[str] = []
        path = self.corpus_path
        if not path.exists():
            logger.warning("Corpus file not found: %s", path)
            return [], warnings
        if not path.is_file():
            logger.warning("Corpus path is not a file: %s", path)
            return [], warnings

        records: list[dict[str, Any]] = []
        seen: set[str] = set()
        try:
            with path.open("r", encoding="utf-8") as handle:
                for line_number, raw_line in enumerate(handle, start=1):
                    line = raw_line.strip()
                    if not line:
                        continue
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError as exc:
                        logger.warning(
                            "Skipping malformed corpus line %d: %s", line_number, exc
                        )
                        _add_warning(warnings, WARN_INVALID_RECORD)
                        continue
                    if not isinstance(record, dict):
                        _add_warning(warnings, WARN_INVALID_RECORD)
                        continue
                    if not _valid_record(record):
                        logger.warning(
                            "Skipping corpus line %d: missing required fields", line_number
                        )
                        _add_warning(warnings, WARN_INVALID_RECORD)
                        continue
                    chunk_id = str(record["chunk_id"])
                    if chunk_id in seen:
                        logger.warning("Duplicate chunk_id %s skipped", chunk_id)
                        _add_warning(warnings, WARN_DUPLICATE_CHUNK_ID)
                        continue
                    seen.add(chunk_id)
                    records.append(record)
        except OSError as exc:
            logger.error("Could not read corpus %s: %s", path, exc)
            return [], warnings
        return records, warnings

    # ------------------------------------------------------------------- cache
    def _try_load_cache(self, corpus_hash: str) -> tuple[np.ndarray, list[str]] | None:
        path = self.cache_path
        if not path.exists():
            return None
        try:
            with np.load(path, allow_pickle=False) as cache:
                missing = [key for key in _CACHE_KEYS if key not in cache]
                if missing:
                    raise ValueError(f"missing keys: {missing}")
                cached_hash = str(cache["corpus_hash"].item())
                cached_model = str(cache["model_name"].item())
                embeddings = np.asarray(cache["embeddings"], dtype=np.float32)
                chunk_ids = [str(value) for value in cache["chunk_ids"].tolist()]
        except Exception as exc:
            logger.warning("Ignoring unreadable embedding cache %s: %s", path, exc)
            _add_warning(self._warnings, WARN_CACHE_INVALID)
            return None

        if cached_hash != corpus_hash or cached_model != self.model_name:
            logger.info(
                "Embedding cache stale (corpus/model changed); rebuilding index"
            )
            _add_warning(self._warnings, WARN_CACHE_MISMATCH)
            return None

        if embeddings.ndim != 2 or embeddings.shape[0] != len(chunk_ids):
            logger.warning("Embedding cache shape mismatch; rebuilding")
            _add_warning(self._warnings, WARN_CACHE_INVALID)
            return None

        if len(set(chunk_ids)) != len(chunk_ids) or set(chunk_ids) != set(self._chunk_ids):
            logger.warning("Embedding cache does not match corpus chunk IDs; rebuilding")
            _add_warning(self._warnings, WARN_CACHE_MISMATCH)
            return None

        # Row order in a cache may differ if the JSONL lines were reordered.
        if chunk_ids != self._chunk_ids:
            order = {chunk_id: row for row, chunk_id in enumerate(chunk_ids)}
            embeddings = embeddings[[order[chunk_id] for chunk_id in self._chunk_ids]]

        encoder_dim = (
            self._encoder_dimension(self._encoder) if self._encoder is not None else None
        )
        if encoder_dim is not None and embeddings.shape[1] != encoder_dim:
            logger.warning(
                "Embedding cache dimension %d != encoder dimension %d; rebuilding",
                embeddings.shape[1],
                encoder_dim,
            )
            _add_warning(self._warnings, WARN_CACHE_MISMATCH)
            return None

        if not np.all(np.isfinite(embeddings)):
            logger.warning("Embedding cache contains non-finite values; rebuilding")
            _add_warning(self._warnings, WARN_CACHE_INVALID)
            return None

        return _l2_normalise(embeddings), list(self._chunk_ids)

    def _write_cache(self, corpus_hash: str) -> None:
        path = self.cache_path
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_name(path.name + ".tmp")
            with temporary.open("wb") as handle:
                np.savez_compressed(
                    handle,
                    embeddings=self._embeddings.astype(np.float32),
                    chunk_ids=np.asarray(self._chunk_ids, dtype=str),
                    corpus_hash=np.asarray(corpus_hash),
                    model_name=np.asarray(self.model_name),
                )
            os.replace(temporary, path)
        except OSError as exc:  # non-fatal: the in-memory index is still valid
            logger.warning("Could not write embedding cache %s: %s", path, exc)
            self._error = self._error or f"cache write failed: {exc}"

    # ------------------------------------------------------------------- debug
    def summary(self) -> dict[str, Any]:
        """Small serialisable description for the UI/status sidebar."""
        return {
            "corpus_path": str(self.corpus_path),
            "cache_path": str(self.cache_path),
            "corpus_hash": self._corpus_hash,
            "model_name": self.model_name,
            "corpus_size": self.corpus_size,
            "size": self.size,
            "dimension": self.dimension,
            "warnings": self.warnings,
            "error": self._error,
        }


def _l2_normalise(matrix: np.ndarray) -> np.ndarray:
    """Return a float32 L2-normalised copy; zero rows stay zero."""

    matrix = np.asarray(matrix, dtype=np.float32)
    if matrix.ndim != 2:
        return matrix
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return (matrix / norms).astype(np.float32)


def _valid_record(record: dict[str, Any]) -> bool:
    for field in REQUIRED_FIELDS:
        value = record.get(field)
        if not isinstance(value, str) or not value.strip():
            return False
    return True


def _add_warning(warnings: list[str], code: str) -> None:
    if code not in warnings:
        warnings.append(code)


__all__ = [
    "EmbeddingStore",
    "Encoder",
    "SentenceTransformerEncoder",
    "compute_corpus_hash",
    "REQUIRED_FIELDS",
    "HASH_PREFIX",
]
