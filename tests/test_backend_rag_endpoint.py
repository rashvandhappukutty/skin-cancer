"""Tests for the FastAPI /rag-chat endpoint integrated into backend/main.py."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))


def test_rag_chat_endpoint_returns_grounded_payload(monkeypatch):
    os.environ.setdefault("GROQ_API_KEY", "test-placeholder-key")
    import main as backend_main
    from rag.clinical_assistant import AssistantResult
    from rag.retriever import RetrievalHit, RetrievalResult

    class FakeAssistant:
        def answer(self, question, *, rag_enabled=True, prediction_context=None, top_k=None, threshold=None):
            hit = RetrievalHit(
                chunk_id="D02-P01-C02",
                doc_id="D02",
                score=0.71,
                text="UV exposure is a major risk factor for melanoma.",
                page=1,
                section="Risk Factors",
                source_title="Melanoma Treatment (PDQ)",
                url_or_path="https://www.cancer.gov/types/skin/hp/melanoma-treatment-pdq",
                review_status="pending_review",
            )
            retrieval = RetrievalResult(
                query=question,
                top_k=top_k or 4,
                threshold=threshold if threshold is not None else 0.35,
                abstained_retrieval=False,
                corpus_hash="sha256:test",
                passages=[hit],
                trace_id="trace-api-001",
                latency_ms=12.5,
                embedding_model="all-MiniLM-L6-v2",
                warnings=[],
            )
            return AssistantResult(
                answer="UV exposure is a risk factor for melanoma [D02-P01-C02].",
                cited_ids=["D02-P01-C02"],
                valid_citations=["D02-P01-C02"],
                invalid_citations=[],
                uncited_claim_warning=False,
                abstained=False,
                rag_enabled=rag_enabled,
                retrieval=retrieval,
                safety_flags=[],
                model="llama3.2",
                latency_ms=42.0,
                prompt="prompt",
                warnings=[],
            )

    monkeypatch.setattr(backend_main, "get_rag_assistant", lambda: FakeAssistant())
    client = TestClient(backend_main.app)

    root_resp = client.get("/")
    assert root_resp.status_code == 200

    graphs_resp = client.get("/get-graphs")
    assert graphs_resp.status_code == 200
    assert "phase5_final_roc" in graphs_resp.json()

    rag_resp = client.post("/rag-chat", json={"question": "How does UV exposure relate to melanoma?"})
    assert rag_resp.status_code == 200
    payload = rag_resp.json()
    assert payload["cited_ids"] == ["D02-P01-C02"]
    assert payload["valid_citations"] == ["D02-P01-C02"]
    assert payload["abstained"] is False
    assert len(payload["passages"]) == 1
    assert payload["passages"][0]["chunk_id"] == "D02-P01-C02"


def test_rag_chat_endpoint_surfaces_llm_error_as_503(monkeypatch):
    os.environ.setdefault("GROQ_API_KEY", "test-placeholder-key")
    import main as backend_main
    from core import LLMError

    class FailingAssistant:
        def answer(self, *_args, **_kwargs):
            raise LLMError("Ollama unreachable")

    monkeypatch.setattr(backend_main, "get_rag_assistant", lambda: FailingAssistant())
    client = TestClient(backend_main.app)

    resp = client.post("/rag-chat", json={"question": "Test question"})
    assert resp.status_code == 503
    assert "Ollama unreachable" in resp.json()["detail"]
