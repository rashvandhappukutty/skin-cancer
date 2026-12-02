"""Tests for intelligent query routing and general + clinical RAG assistant."""

from __future__ import annotations

from rag.assistant_router import GeneralClinicalAssistant, classify_query
from rag.retriever import RetrievalHit, RetrievalResult


class FakeResponse:
    def __init__(self, content: str):
        self._payload = {"message": {"role": "assistant", "content": content}}
        self.status_code = 200

    def json(self):
        return self._payload

    def raise_for_status(self):
        return None


class FakeRetriever:
    def __init__(self, passages):
        self._passages = passages
        self.calls = []

    def retrieve(self, query, *, top_k=None, threshold=None):
        self.calls.append({"query": query, "top_k": top_k, "threshold": threshold})
        return RetrievalResult(
            query=query,
            top_k=top_k or 4,
            threshold=threshold if threshold is not None else 0.25,
            abstained_retrieval=not self._passages,
            corpus_hash="sha256:test",
            passages=list(self._passages),
            trace_id="trace-router-001",
            latency_ms=5.0,
            embedding_model="all-MiniLM-L6-v2",
            warnings=[],
        )


def test_classify_query_routes_correctly():
    assert classify_query("What is artificial intelligence?") == "general"
    assert classify_query("Explain Python decorators with an example.") == "general"
    assert classify_query("Solve 25 * 48.") == "general"
    assert classify_query("What is melanoma?") == "clinical_rag"
    assert classify_query("Explain the ABCDE rule.") == "clinical_rag"
    assert classify_query("What does a Grad-CAM heatmap represent?") == "project_context"
    assert classify_query("Explain the architecture of SKIN-FUSE Net.") == "project_context"


def test_followup_preserves_clinical_route():
    history = [
        {"role": "user", "text": "What is melanoma?"},
        {"role": "assistant", "text": "Melanoma is a cancer of melanocytes [D02-P01-C01]."},
    ]
    assert classify_query("Tell me more about it", history=history) == "clinical_rag"
    assert classify_query("Explain Python decorators", history=history) == "general"


def test_general_query_skips_clinical_rag(monkeypatch):
    import rag.assistant_router as mod

    called_urls = []

    def fake_post(url, json=None, timeout=None):
        called_urls.append((url, json))
        return FakeResponse("25 × 48 = 1200.")

    monkeypatch.setattr(mod.requests, "post", fake_post)
    retriever = FakeRetriever(passages=[])
    assistant = GeneralClinicalAssistant(retriever=retriever)

    res = assistant.answer("Solve 25 × 48.")
    assert res.route == "general"
    assert res.rag_enabled is False
    assert retriever.calls == []
    assert res.cited_ids == []
    assert "1200" in res.answer


def test_clinical_query_uses_rag_and_validates_citations(monkeypatch):
    import rag.assistant_router as mod

    def fake_post(url, json=None, timeout=None):
        return FakeResponse("A stands for Asymmetry and E stands for Evolving [D03-P01-C01].")

    monkeypatch.setattr(mod.requests, "post", fake_post)
    hit = RetrievalHit(
        chunk_id="D03-P01-C01",
        doc_id="D03",
        score=0.61,
        text="A is for Asymmetry... E is for Evolving...",
        page=1,
        section="ABCDEs of melanoma",
        source_title="What to look for: ABCDEs of melanoma",
        url_or_path="https://www.aad.org/public/diseases/skin-cancer/find/at-risk/abcdes",
        review_status="pending_review",
    )
    retriever = FakeRetriever(passages=[hit])
    assistant = GeneralClinicalAssistant(retriever=retriever)

    res = assistant.answer("Explain the ABCDE rule.")
    assert res.route == "clinical_rag"
    assert res.rag_enabled is True
    assert len(retriever.calls) == 1
    assert res.valid_citations == ["D03-P01-C01"]
    assert res.invalid_citations == []
