"""Clinical assistant tests with fully monkeypatched HTTP (no live LLM calls)."""

from __future__ import annotations

import json
import types

import pytest

EVIDENCE_TEXT = (
    "The workshop manual states that the inspection card is signed after each check."
)
EVIDENCE_ID = "D01-P03-C02"
INVALID_ID = "D99-P99-C99"
QUESTION = "What does the inspection procedure require?"


class FakeResponse:
    def __init__(self, payload):
        self._payload = payload
        self.status_code = 200
        self.text = json.dumps(payload)

    def json(self):
        return self._payload

    def raise_for_status(self):
        return None


class FakeRetriever:
    def __init__(self, result, *, fail_if_called=False):
        self.result = result
        self.fail_if_called = fail_if_called
        self.calls = []

    def retrieve(self, query, *, top_k=None, threshold=None, **kwargs):
        if self.fail_if_called:
            raise AssertionError("retriever must not be called on this path")
        self.calls.append({"query": query, "top_k": top_k, "threshold": threshold})
        return self.result


@pytest.fixture
def clinical_env(module_loader):
    clinical = module_loader("rag.clinical_assistant")
    retriever = module_loader("rag.retriever")
    return clinical, retriever


def _make_hit(retriever_module):
    return retriever_module.RetrievalHit(
        chunk_id=EVIDENCE_ID,
        doc_id="D01",
        score=0.91,
        text=EVIDENCE_TEXT,
        page=3,
        section="Inspection",
        source_title="Synthetic workshop manual",
        url_or_path="tests://synthetic",
        review_status="pending_review",
    )


def _make_result(retriever_module, passages):
    return retriever_module.RetrievalResult(
        query=QUESTION,
        top_k=4,
        threshold=0.35,
        abstained_retrieval=not passages,
        corpus_hash="sha256:test-corpus",
        passages=list(passages),
        trace_id="trace-test-0001",
        latency_ms=1.25,
        embedding_model="fake-mini-encoder",
        warnings=[],
    )


def _install_http(monkeypatch, clinical_module, handler):
    """Patch the common local-LLM transports and return the call log."""
    import requests as requests_module

    calls = []

    def post(url, *args, **kwargs):
        calls.append({"url": str(url), "kwargs": kwargs})
        return handler(calls)

    monkeypatch.setattr(requests_module, "post", post)

    for attribute in ("httpx", "requests"):
        candidate = getattr(clinical_module, attribute, None)
        if candidate is not None and hasattr(candidate, "post"):
            monkeypatch.setattr(candidate, "post", post, raising=False)

    if hasattr(clinical_module, "post"):
        monkeypatch.setattr(clinical_module, "post", post, raising=False)

    urllib_module = getattr(clinical_module, "urllib", None)
    if urllib_module is not None and hasattr(urllib_module, "request"):
        def urlopen(_request, *args, **kwargs):
            payload = handler(calls)
            if isinstance(payload, Exception):
                raise payload

            class _Response:
                def read(self):
                    return json.dumps(payload).encode("utf-8")

                def __enter__(self):
                    return self

                def __exit__(self, *exc):
                    return False

            return _Response()

        try:
            monkeypatch.setattr(urllib_module.request, "urlopen", urlopen)
        except AttributeError:
            pass

    return calls


def _assistant(clinical_module, retriever):
    return clinical_module.ClinicalAssistant(
        retriever=retriever,
        model="llama3.2",
        host="http://test.invalid:11434",
        timeout=5,
    )


def test_grounded_answer_validates_citations_and_builds_prompt(
    clinical_env, monkeypatch
):
    clinical_module, retriever_module = clinical_env
    passages = [_make_hit(retriever_module)]
    retrieval_result = _make_result(retriever_module, passages)
    retriever = FakeRetriever(retrieval_result)

    answer_text = (
        "The inspection card is signed after each check "
        f"[{EVIDENCE_ID}]. An additional marker [{INVALID_ID}] is not in evidence."
    )
    calls = _install_http(monkeypatch, clinical_module, lambda _calls: FakeResponse(
        {"response": answer_text, "done": True, "model": "llama3.2"}
    ))

    assistant = _assistant(clinical_module, retriever)
    result = assistant.answer(QUESTION, rag_enabled=True)

    assert calls, "expected exactly one monkeypatched LLM call"
    assert len(retriever.calls) == 1

    assert result.answer == answer_text
    assert result.abstained is False
    assert result.rag_enabled is True
    assert result.retrieval is not None
    assert EVIDENCE_ID in result.cited_ids
    assert EVIDENCE_ID in result.valid_citations
    assert INVALID_ID in result.invalid_citations
    assert INVALID_ID not in result.valid_citations
    assert result.warnings, "an invalid citation must raise a warning"

    prompt = result.prompt or ""
    assert EVIDENCE_TEXT in prompt
    assert EVIDENCE_ID in prompt
    assert "[chunk_id]" in prompt or "[D" in prompt

    lowered = prompt.lower()
    assert "diagnos" in lowered, "prompt must forbid diagnosis"
    assert "prescri" in lowered, "prompt must forbid prescription"
    assert any(word in lowered for word in ("stage", "prognos", "reassur")), (
        "prompt must forbid stage/prognosis/reassurance"
    )
    assert any(
        marker in lowered
        for marker in ("evidence:", "<evidence", "evidence start", "untrusted", "```")
    ), "prompt must explicitly delimit evidence as data"


def test_abstention_makes_no_llm_call(clinical_env, monkeypatch):
    clinical_module, retriever_module = clinical_env
    retrieval_result = _make_result(retriever_module, [])
    retriever = FakeRetriever(retrieval_result)

    calls = _install_http(monkeypatch, clinical_module, lambda _calls: FakeResponse(
        {"response": "This must never be used."}
    ))

    assistant = _assistant(clinical_module, retriever)
    result = assistant.answer(QUESTION, rag_enabled=True)

    assert calls == [], "abstention path must not call the LLM"
    assert retriever.calls, "retrieval should still have been attempted"
    assert result.abstained is True
    assert result.cited_ids == []
    answer_lower = result.answer.lower()
    assert any(
        marker in answer_lower
        for marker in ("insufficient evidence", "no evidence", "abstain", "cannot answer")
    ), f"unexpected abstention message: {result.answer!r}"


def test_rag_disabled_baseline_is_flagged(clinical_env, monkeypatch):
    clinical_module, retriever_module = clinical_env
    # Retrieving on the RAG-off baseline must never happen.
    retriever = FakeRetriever(_make_result(retriever_module, []), fail_if_called=True)

    calls = _install_http(monkeypatch, clinical_module, lambda _calls: FakeResponse(
        {"response": "Evidence-free baseline response."}
    ))

    assistant = _assistant(clinical_module, retriever)
    result = assistant.answer(QUESTION, rag_enabled=False)

    assert len(calls) == 1
    assert retriever.calls == []
    assert result.rag_enabled is False
    assert "rag_disabled_baseline" in result.safety_flags
    assert result.abstained is False
    assert result.prompt is not None
    assert EVIDENCE_TEXT not in result.prompt


def test_ollama_failure_raises_llm_error(clinical_env, monkeypatch):
    clinical_module, retriever_module = clinical_env
    import requests as requests_module
    from core import LLMError

    passages = [_make_hit(retriever_module)]
    retriever = FakeRetriever(_make_result(retriever_module, passages))

    def failing_post(*_args, **_kwargs):
        raise requests_module.ConnectionError("connection refused by test double")

    monkeypatch.setattr(requests_module, "post", failing_post)
    for attribute in ("httpx", "requests"):
        candidate = getattr(clinical_module, attribute, None)
        if candidate is not None and hasattr(candidate, "post"):
            monkeypatch.setattr(candidate, "post", failing_post, raising=False)
    if hasattr(clinical_module, "post"):
        monkeypatch.setattr(clinical_module, "post", failing_post, raising=False)

    assistant = _assistant(clinical_module, retriever)
    with pytest.raises(LLMError):
        assistant.answer(QUESTION, rag_enabled=True)


def test_assistant_does_not_change_prediction_context(clinical_env, monkeypatch):
    """The assistant may receive model output but must not mutate it."""
    clinical_module, retriever_module = clinical_env
    passages = [_make_hit(retriever_module)]
    retriever = FakeRetriever(_make_result(retriever_module, passages))

    _install_http(monkeypatch, clinical_module, lambda _calls: FakeResponse(
        {"response": f"Grounded note [{EVIDENCE_ID}]."}
    ))

    prediction_context = {
        "status": "pending_assets",
        "malignancy_probability": None,
        "prediction": None,
    }
    snapshot = dict(prediction_context)

    assistant = _assistant(clinical_module, retriever)
    result = assistant.answer(
        QUESTION, rag_enabled=True, prediction_context=prediction_context
    )

    assert prediction_context == snapshot, "assistant mutated the classifier output"
    assert result.rag_enabled is True
