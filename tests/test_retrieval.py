"""Retrieval tests with a deterministic fake encoder and a synthetic corpus."""

from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path

import pytest


@pytest.fixture
def retrieval(monkeypatch, fake_sentence_transformers, module_loader, patch_encoder_on_store):
    store_module = module_loader("rag.embedding_store")
    retriever_module = module_loader("rag.retriever")
    patch_encoder_on_store(store_module)
    return {
        "store": store_module,
        "retriever": retriever_module,
        "encoder": fake_sentence_transformers,
    }


def _build_store(modules, corpus_path, cache_path, encoder):
    store = modules["store"].EmbeddingStore(
        corpus_path=corpus_path,
        cache_path=cache_path,
        model_name="fake-mini-encoder",
    )
    # Best-effort injection for implementations that keep the encoder on the
    # instance instead of constructing it directly from the patched class.
    for attribute in ("_encoder", "_model", "encoder", "model"):
        if hasattr(store, attribute):
            try:
                setattr(store, attribute, encoder)
            except Exception:  # noqa: BLE001 - frozen slots are fine, constructor patch wins
                pass
    store.build()
    return store


def test_retrieval_ranks_relevant_neutral_chunk_first(retrieval, tmp_corpus):
    store = _build_store(
        retrieval, tmp_corpus["path"], tmp_corpus["cache_path"], retrieval["encoder"]
    )
    retriever = retrieval["retriever"].Retriever(store=store)

    result = retriever.retrieve(tmp_corpus["query"], top_k=3, threshold=0.0)

    assert result.query == tmp_corpus["query"]
    assert result.abstained_retrieval is False
    assert result.passages, "expected at least one retrieved passage"
    assert result.passages[0].chunk_id == tmp_corpus["expected_id"]

    scores = [hit.score for hit in result.passages]
    assert scores == sorted(scores, reverse=True), "passages must be ranked by score"
    assert len(result.passages) <= 3
    assert result.top_k == 3
    assert result.threshold == 0.0
    assert isinstance(result.corpus_hash, str) and result.corpus_hash
    assert isinstance(result.trace_id, str) and result.trace_id
    assert isinstance(result.embedding_model, str) and result.embedding_model
    assert result.latency_ms >= 0.0

    hit = result.passages[0]
    assert hit.doc_id
    assert hit.text
    assert hit.source_title
    assert hit.review_status == "pending_review"


def test_retrieval_threshold_abstains(retrieval, tmp_corpus):
    store = _build_store(
        retrieval, tmp_corpus["path"], tmp_corpus["cache_path"], retrieval["encoder"]
    )
    retriever = retrieval["retriever"].Retriever(store=store)

    result = retriever.retrieve(tmp_corpus["query"], top_k=4, threshold=0.999)

    assert result.abstained_retrieval is True
    assert result.passages == []
    assert result.threshold == 0.999


def test_retrieval_respects_top_k(retrieval, tmp_corpus):
    store = _build_store(
        retrieval, tmp_corpus["path"], tmp_corpus["cache_path"], retrieval["encoder"]
    )
    retriever = retrieval["retriever"].Retriever(store=store)

    result = retriever.retrieve(tmp_corpus["query"], top_k=2, threshold=-1.0)
    assert len(result.passages) <= 2
    assert result.top_k == 2


def test_empty_corpus_abstains_without_crashing(retrieval, tmp_empty_corpus, tmp_path):
    from core import SkinFuseError

    try:
        store = _build_store(
            retrieval,
            tmp_empty_corpus,
            tmp_path / "empty_embeddings.npz",
            retrieval["encoder"],
        )
    except SkinFuseError:
        # A typed asset error is acceptable while building; retrieval itself
        # must still fail closed on an empty store.
        store = retrieval["store"].EmbeddingStore(
            corpus_path=tmp_empty_corpus,
            cache_path=tmp_path / "empty_embeddings.npz",
            model_name="fake-mini-encoder",
        )

    retriever = retrieval["retriever"].Retriever(store=store)
    result = retriever.retrieve("bicycle wheel", top_k=4, threshold=0.0)

    assert result.abstained_retrieval is True
    assert result.passages == []
    joined = " ".join(result.warnings).upper()
    assert "NO_CORPUS" in joined, f"expected NO_CORPUS warning, got {result.warnings!r}"


def test_cache_invalidated_when_corpus_hash_changes(retrieval, tmp_corpus):
    corpus_path = tmp_corpus["path"]
    cache_path = tmp_corpus["cache_path"]

    first_store = _build_store(retrieval, corpus_path, cache_path, retrieval["encoder"])
    first_hash = first_store.corpus_hash
    first_size = first_store.size
    assert first_hash
    assert first_size == len(tmp_corpus["chunks"])
    assert cache_path.exists()

    # Append one neutral chunk and rebuild against the same cache path.
    extra_text = (
        "Solar panel cleaning uses a soft brush and plain water. The crew records the "
        "panel row, the date, and the observed dust level. Inverters are checked after "
        "cleaning to confirm that output returns to the expected range."
    )
    extra = {
        "chunk_id": "D03-P01-C01",
        "doc_id": "D03",
        "source_title": "Synthetic test source",
        "publisher": "Test publisher",
        "source_version": "test-only-1",
        "source_date": "2026-01-01",
        "url_or_path": "tests://synthetic",
        "license_permission": "synthetic test fixture",
        "review_status": "pending_review",
        "page": 1,
        "section": "Test section",
        "word_count": len(extra_text.split()),
        "text": extra_text,
        "sha256": hashlib.sha256(extra_text.encode("utf-8")).hexdigest(),
    }
    with corpus_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(extra, ensure_ascii=False) + "\n")

    second_store = _build_store(retrieval, corpus_path, cache_path, retrieval["encoder"])
    assert second_store.corpus_hash != first_hash, "corpus hash must invalidate the cache"
    assert second_store.size == first_size + 1

    # An unchanged corpus must reuse the cache and keep the same hash/size.
    third_store = _build_store(retrieval, corpus_path, cache_path, retrieval["encoder"])
    assert third_store.corpus_hash == second_store.corpus_hash
    assert third_store.size == second_store.size

    retriever = retrieval["retriever"].Retriever(store=second_store)
    result = retriever.retrieve("solar panel cleaning dust", top_k=3, threshold=0.0)
    assert result.passages
    assert result.passages[0].chunk_id == "D03-P01-C01"


def test_retrieval_trace_logging_and_export(
    retrieval, tmp_corpus, tmp_path, monkeypatch, module_loader
):
    logger_module = module_loader("rag.retrieval_logger")
    from core import settings as core_settings

    log_dir = tmp_path / "logs"
    retrieval_dir = log_dir / "retrieval"
    tmp_settings = dataclasses.replace(
        core_settings, log_dir=log_dir, retrieval_log_dir=retrieval_dir
    )
    monkeypatch.setattr(logger_module, "settings", tmp_settings, raising=False)

    store = _build_store(
        retrieval, tmp_corpus["path"], tmp_corpus["cache_path"], retrieval["encoder"]
    )
    retriever = retrieval["retriever"].Retriever(store=store)
    result = retriever.retrieve(tmp_corpus["query"], top_k=3, threshold=0.0)

    log_path = Path(logger_module.log_retrieval(result))
    assert log_path.exists(), f"retrieval log not written: {log_path}"
    lines = [line for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert lines, "retrieval log is empty"
    payload = json.loads(lines[-1])
    blob = json.dumps(payload).lower()
    assert result.query.lower() in blob
    assert tmp_corpus["expected_id"].lower() in blob
    assert result.trace_id.lower() in blob
    assert result.corpus_hash.lower() in blob
    assert "embedding" in blob
    assert "threshold" in blob

    export_path = Path(logger_module.export_trace(result, tmp_path / "trace.json"))
    assert export_path.exists()
    exported = json.loads(export_path.read_text(encoding="utf-8"))
    exported_blob = json.dumps(exported).lower()
    assert result.query.lower() in exported_blob
    assert tmp_corpus["expected_id"].lower() in exported_blob
