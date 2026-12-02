"""Live RAG integration test.

Skipped unless a real candidate corpus and Ollama llama3.2 are available.
All metric claims from this test are mechanical trace checks, not clinical
performance claims.
"""

from __future__ import annotations

import pytest

pytestmark = [
    pytest.mark.integration,
    pytest.mark.requires_corpus,
    pytest.mark.requires_ollama,
]

MANUAL_QUESTION = "What is the ABCDE rule?"


def test_live_retrieval_returns_a_valid_trace(requires_corpus, module_loader):
    retriever_module = module_loader("rag.retriever")
    retriever = retriever_module.Retriever()

    result = retriever.retrieve(MANUAL_QUESTION, top_k=4, threshold=0.0)

    assert result.query == MANUAL_QUESTION
    assert isinstance(result.corpus_hash, str) and result.corpus_hash
    assert isinstance(result.trace_id, str) and result.trace_id
    assert result.latency_ms >= 0.0
    assert len(result.passages) <= 4
    scores = [hit.score for hit in result.passages]
    assert scores == sorted(scores, reverse=True)
    for hit in result.passages:
        assert hit.chunk_id
        assert hit.text.strip()
        assert hit.review_status, "every candidate passage must carry review status"


def test_live_grounded_answer_or_explicit_abstention(
    requires_corpus, requires_ollama, module_loader
):
    retriever_module = module_loader("rag.retriever")
    clinical_module = module_loader("rag.clinical_assistant")

    retriever = retriever_module.Retriever()
    assistant = clinical_module.ClinicalAssistant(retriever=retriever)

    result = assistant.answer(MANUAL_QUESTION, rag_enabled=True)

    assert result.retrieval is not None, "assistant must expose its retrieval trace"
    retrieved_ids = {hit.chunk_id for hit in result.retrieval.passages}
    assert set(result.cited_ids) <= retrieved_ids, (
        "assistant cited IDs that were not retrieved: "
        f"{set(result.cited_ids) - retrieved_ids}"
    )
    assert not result.invalid_citations, (
        f"invalid citations returned: {result.invalid_citations}"
    )

    if result.abstained:
        # A correct abstention means retrieval itself found no qualifying passage.
        assert result.retrieval.abstained_retrieval or not result.retrieval.passages, (
            "assistant abstained even though retrieval returned qualifying evidence"
        )
        assert not result.cited_ids
        assert result.answer.strip(), "abstention must still return a clear message"
    else:
        assert result.answer.strip(), "grounded answer must not be empty"
        assert result.cited_ids, "grounded answer must cite at least one retrieved chunk"
