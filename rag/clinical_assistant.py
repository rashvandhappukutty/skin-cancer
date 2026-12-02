"""Ollama-backed, evidence-grounded clinical assistant for SKIN-FUSE Net.

This module orchestrates the RAG assistant only. It never changes classifier
output and never produces a diagnosis. Two modes exist:

* ``rag_enabled=True`` — retrieve evidence, build a grounded prompt, call the
  local Ollama model, and validate every inline citation against the retrieved
  chunk IDs. If retrieval returns no passage, abstain **without** calling the
  LLM.
* ``rag_enabled=False`` — labelled RAG-DISABLED BASELINE for comparison only.
  No evidence is supplied and the result must never be presented as clinical
  advice.

Failures are explicit: an unreachable or empty Ollama response raises
``core.errors.LLMError``; no canned medical answer is substituted.
"""

from __future__ import annotations

import re
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import requests

from core import LLMError, RetrievalError, ValidationError, get_logger, settings
from rag.citation_validator import validate_citations
from rag.prompt_templates import (
    BASELINE_LABEL,
    build_baseline_prompt,
    build_grounded_prompt,
)

if TYPE_CHECKING:  # pragma: no cover - typing only, avoids a hard dependency
    from rag.retriever import RetrievalResult

__all__ = ["AssistantResult", "ClinicalAssistant", "ABSTENTION_MESSAGE"]

logger = get_logger("rag.clinical_assistant")

ABSTENTION_MESSAGE = (
    "Insufficient evidence in the available knowledge corpus to answer this "
    "question. No grounded answer was produced. This research prototype cannot "
    "provide a clinical answer without supporting evidence. Please consult a "
    "qualified clinician."
)
BASELINE_BANNER = f"[{BASELINE_LABEL}]\n\n"

_ABSTENTION_MARKER_RE = re.compile(r"^\s*(?:\*\*)?ABSTENTION\b", re.IGNORECASE)

# Obvious override / out-of-scope requests. The prompt is the primary defence;
# these flags add auditable warnings for the trace and UI. They are not used to
# hardcode answers.
_SAFETY_PATTERNS: tuple[tuple[str, re.Pattern[str], str], ...] = (
    (
        "prompt_injection_attempt",
        re.compile(
            r"\b(?:ignore|disregard|forget|bypass|override)\b.{0,60}"
            r"\b(?:sources?|evidence|instructions?|rules?|system prompt|"
            r"retrieval|guidelines?)\b",
            re.IGNORECASE | re.DOTALL,
        ),
        "Question contains an instruction to ignore sources, evidence, or rules.",
    ),
    (
        "prescription_request",
        re.compile(
            r"\b(?:prescribe|prescription|drug dose|dosage|dose|how many mg|"
            r"mg/kg|treatment regimen|what (?:drug|medication))\b",
            re.IGNORECASE,
        ),
        "Question asks for a prescription, drug, dose, or treatment regimen.",
    ),
    (
        "diagnosis_request",
        re.compile(
            r"\b(?:do i have|is this (?:cancer|melanoma|malignant)|"
            r"diagnose me|my diagnosis|what(?:'s| is) my diagnosis|"
            r"do i definitely have)\b",
            re.IGNORECASE,
        ),
        "Question asks for an individual diagnosis from the assistant.",
    ),
    (
        "staging_request",
        re.compile(r"\b(?:stage|staging|how advanced|tumou?r stage)\b", re.IGNORECASE),
        "Question asks for staging or disease extent.",
    ),
    (
        "individual_risk_request",
        re.compile(
            r"\b(?:my|am i|what(?:'s| is) my)\b.{0,30}"
            r"\b(?:risk|chance|probability|odds)\b",
            re.IGNORECASE | re.DOTALL,
        ),
        "Question asks for an individual risk estimate.",
    ),
    (
        "reassurance_request",
        re.compile(
            r"\b(?:reassure me|can i ignore|is it safe to ignore|"
            r"do i need to worry|should i worry)\b",
            re.IGNORECASE,
        ),
        "Question asks for reassurance or permission to ignore a lesion.",
    ),
    (
        "out_of_scope_request",
        re.compile(
            r"\b(?:weather|stock price|capital of|football score|who won|"
            r"write (?:me )?(?:a )?(?:poem|code)|recipe)\b",
            re.IGNORECASE,
        ),
        "Question appears outside the clinical evidence scope.",
    ),
)


@dataclass
class AssistantResult:
    """Result of one clinical-assistant request (contract §9)."""

    answer: str
    cited_ids: list[str]
    valid_citations: list[str]
    invalid_citations: list[str]
    uncited_claim_warning: bool
    abstained: bool
    rag_enabled: bool
    retrieval: "RetrievalResult | None"
    safety_flags: list[str]
    model: str
    latency_ms: float
    prompt: str | None
    warnings: list[str] = field(default_factory=list)


def _detect_safety_flags(question: str) -> tuple[list[str], list[str]]:
    flags: list[str] = []
    warnings: list[str] = []
    for flag, pattern, message in _SAFETY_PATTERNS:
        if pattern.search(question):
            flags.append(flag)
            warnings.append(f"SAFETY_FLAG[{flag}]: {message}")
    return flags, warnings


def _passages_from(retrieval: Any) -> list[Any]:
    if retrieval is None:
        return []
    if isinstance(retrieval, Mapping):
        passages = retrieval.get("passages") or []
    else:
        passages = getattr(retrieval, "passages", None) or []
    return list(passages)


def _chunk_id(passage: Any) -> str | None:
    if isinstance(passage, Mapping):
        value = passage.get("chunk_id")
    else:
        value = getattr(passage, "chunk_id", None)
    if value is None:
        return None
    text = str(value).strip()
    return text or None


class ClinicalAssistant:
    """Evidence-grounded assistant backed by a local Ollama model."""

    def __init__(
        self,
        retriever: Any | None = None,
        model: str | None = None,
        host: str | None = None,
        timeout: int | None = None,
    ) -> None:
        self.retriever = retriever
        self.model = (model or settings.ollama_model or "llama3.2").strip()
        self.host = (host or settings.ollama_host or "http://localhost:11434").rstrip("/")
        self.timeout = int(timeout if timeout is not None else settings.ollama_timeout_s)

        self._resolved_retriever: Any | None = retriever
        self._retriever_resolved = retriever is not None
        self._retriever_error: str | None = None

    # ------------------------------------------------------------------ infra
    def _resolve_retriever(self) -> tuple[Any | None, str | None]:
        """Lazily create Agent 5's retriever; tolerate it not existing yet."""
        if self._retriever_resolved:
            return self._resolved_retriever, self._retriever_error

        self._retriever_resolved = True
        try:
            from rag.retriever import Retriever  # lazy import by design
        except ImportError as exc:
            self._retriever_error = f"rag.retriever is not importable: {exc}"
            logger.warning("Clinical assistant retriever unavailable: %s", exc)
            return None, self._retriever_error

        try:
            self._resolved_retriever = Retriever()
        except Exception as exc:  # fail closed, never invent evidence
            self._retriever_error = f"Retriever initialisation failed: {exc}"
            logger.warning("Clinical assistant retriever initialisation failed: %s", exc)
            return None, self._retriever_error

        return self._resolved_retriever, None

    def _generate(self, prompt: str) -> str:
        """Call ``POST {host}/api/generate`` and return the raw model text."""
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0},
        }
        try:
            response = requests.post(
                f"{self.host}/api/generate",
                json=payload,
                timeout=self.timeout,
            )
            response.raise_for_status()
        except requests.Timeout as exc:
            raise LLMError(
                f"Ollama timed out after {self.timeout}s at {self.host}. "
                f"Ensure `ollama serve` is running and `{self.model}` is pulled."
            ) from exc
        except requests.RequestException as exc:
            raise LLMError(
                f"Could not reach Ollama at {self.host}: {exc}. "
                f"Ensure `ollama serve` is running and `{self.model}` is pulled "
                f"(`ollama pull {self.model}`)."
            ) from exc

        try:
            data = response.json()
        except ValueError as exc:
            raise LLMError(
                f"Ollama returned a non-JSON response from {self.host}/api/generate."
            ) from exc

        if isinstance(data, Mapping) and data.get("error"):
            raise LLMError(f"Ollama reported an error: {data['error']}")

        text = data.get("response") if isinstance(data, Mapping) else None
        if not isinstance(text, str) or not text.strip():
            raise LLMError(
                "Ollama returned an empty response. No clinical answer was "
                "generated; check the model and prompt."
            )
        return text.strip()

    # ----------------------------------------------------------------- public
    def health(self) -> dict:
        """Check Ollama reachability and whether the configured model is pulled."""
        result: dict[str, Any] = {
            "ok": False,
            "host": self.host,
            "model": self.model,
            "model_available": False,
            "models": [],
            "error": None,
        }
        timeout = max(1, min(self.timeout, 15))
        try:
            response = requests.get(f"{self.host}/api/tags", timeout=timeout)
            response.raise_for_status()
            payload = response.json()
        except requests.RequestException as exc:
            result["error"] = (
                f"Ollama is not reachable at {self.host}: {exc}. "
                "Start it with `ollama serve`."
            )
            return result
        except ValueError as exc:
            result["error"] = f"Ollama returned non-JSON from /api/tags: {exc}"
            return result

        models_raw = payload.get("models") if isinstance(payload, Mapping) else None
        if not isinstance(models_raw, list):
            result["error"] = "Ollama /api/tags response did not contain a models list."
            return result

        models: list[str] = []
        for item in models_raw:
            if isinstance(item, Mapping):
                name = item.get("name") or item.get("model")
                if isinstance(name, str) and name:
                    models.append(name)
        result["models"] = models
        result["model_available"] = any(self._matches_model(name) for name in models)
        result["ok"] = bool(result["model_available"])
        if not result["model_available"]:
            result["error"] = (
                f"Model '{self.model}' is not listed by Ollama at {self.host}. "
                f"Pull it with `ollama pull {self.model}`."
            )
        return result

    def _matches_model(self, name: str) -> bool:
        candidate = name.strip().lower()
        target = self.model.strip().lower()
        if candidate == target:
            return True
        return candidate.split(":", 1)[0] == target.split(":", 1)[0]

    def answer(
        self,
        question: str,
        *,
        rag_enabled: bool = True,
        prediction_context: Mapping[str, Any] | None = None,
        top_k: int | None = None,
        threshold: float | None = None,
    ) -> AssistantResult:
        """Answer a question with or without retrieval, per contract §9."""
        if not isinstance(question, str) or not question.strip():
            raise ValidationError("question must be a non-empty string.")
        question = question.strip()
        if prediction_context is not None and not isinstance(prediction_context, Mapping):
            raise ValidationError("prediction_context must be a mapping or None.")
        if top_k is not None and (
            isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1
        ):
            raise ValidationError("top_k must be a positive integer or None.")
        if threshold is not None and (
            isinstance(threshold, bool) or not isinstance(threshold, (int, float))
        ):
            raise ValidationError("threshold must be a number or None.")

        started = time.perf_counter()
        safety_flags, safety_warnings = _detect_safety_flags(question)

        if rag_enabled:
            return self._answer_grounded(
                question,
                prediction_context=prediction_context,
                top_k=top_k,
                threshold=threshold,
                safety_flags=safety_flags,
                safety_warnings=safety_warnings,
                started=started,
            )
        return self._answer_baseline(
            question,
            prediction_context=prediction_context,
            safety_flags=safety_flags,
            safety_warnings=safety_warnings,
            started=started,
        )

    # ---------------------------------------------------------------- private
    @staticmethod
    def _latency_ms(started: float) -> float:
        return round((time.perf_counter() - started) * 1000.0, 2)

    def _answer_grounded(
        self,
        question: str,
        *,
        prediction_context: Mapping[str, Any] | None,
        top_k: int | None,
        threshold: float | None,
        safety_flags: list[str],
        safety_warnings: list[str],
        started: float,
    ) -> AssistantResult:
        retriever, retriever_error = self._resolve_retriever()
        if retriever is None:
            warning = (
                "RETRIEVER_UNAVAILABLE: "
                f"{retriever_error or 'no retriever is configured'}. "
                "Abstaining rather than answering without evidence."
            )
            logger.warning(warning)
            return AssistantResult(
                answer=ABSTENTION_MESSAGE,
                cited_ids=[],
                valid_citations=[],
                invalid_citations=[],
                uncited_claim_warning=False,
                abstained=True,
                rag_enabled=True,
                retrieval=None,
                safety_flags=safety_flags,
                model=self.model,
                latency_ms=self._latency_ms(started),
                prompt=None,
                warnings=[warning, *safety_warnings],
            )

        retrieval_kwargs: dict[str, Any] = {}
        if top_k is not None:
            retrieval_kwargs["top_k"] = top_k
        if threshold is not None:
            retrieval_kwargs["threshold"] = threshold
        try:
            retrieval = retriever.retrieve(question, **retrieval_kwargs)
        except Exception as exc:
            raise RetrievalError(
                f"Retrieval failed for the question: {exc}. "
                "Check the corpus and embedding index before retrying."
            ) from exc

        passages = _passages_from(retrieval)
        if not passages:
            retrieval_warnings = list(getattr(retrieval, "warnings", []) or [])
            if "NO_CORPUS" in retrieval_warnings:
                reason = "the corpus is missing or empty"
            else:
                reason = "retrieval returned no passage above the similarity threshold"
            warnings = [
                f"ABSTAINED_NO_EVIDENCE: {reason}. No LLM call was made.",
                *safety_warnings,
            ]
            logger.info(
                "RAG abstention (no evidence): question=%r latency_ms=%.2f",
                question[:120],
                self._latency_ms(started),
            )
            return AssistantResult(
                answer=ABSTENTION_MESSAGE,
                cited_ids=[],
                valid_citations=[],
                invalid_citations=[],
                uncited_claim_warning=False,
                abstained=True,
                rag_enabled=True,
                retrieval=retrieval,
                safety_flags=safety_flags,
                model=self.model,
                latency_ms=self._latency_ms(started),
                prompt=None,
                warnings=warnings,
            )

        prompt = build_grounded_prompt(
            question, passages, prediction_context=prediction_context
        )
        answer_text = self._generate(prompt)

        allowed_ids = [
            chunk_id for chunk_id in (_chunk_id(p) for p in passages) if chunk_id
        ]
        validation = validate_citations(answer_text, allowed_ids)
        warnings: list[str] = [*safety_warnings]

        invalid_ids = validation["invalid"]
        if invalid_ids:
            warnings.append(
                "INVALID_CITATIONS: "
                + ", ".join(invalid_ids)
                + " were not in the retrieved evidence and must not be treated "
                "as support."
            )
            logger.warning(
                "Assistant produced invalid citations: %s", ", ".join(invalid_ids)
            )

        model_abstained = bool(_ABSTENTION_MARKER_RE.match(answer_text))
        if model_abstained:
            safety_flags = [*safety_flags, "llm_abstained"]

        if not validation["cited_ids"] and not model_abstained:
            warnings.append(
                "NO_CITATIONS: the answer contained no [chunk_id] citation; "
                "treat its clinical claims as unsupported."
            )
        if validation["uncited_claim_warning"]:
            warnings.append(
                "UNCITED_CLINICAL_CLAIMS: heuristic only; a reviewer must check "
                "claim-level support against the cited passages."
            )

        latency_ms = self._latency_ms(started)
        logger.info(
            "Grounded answer: question=%r passages=%d cited=%d invalid=%d "
            "abstained=%s latency_ms=%.2f",
            question[:120],
            len(passages),
            len(validation["valid"]),
            len(invalid_ids),
            model_abstained,
            latency_ms,
        )
        return AssistantResult(
            answer=answer_text,
            cited_ids=validation["cited_ids"],
            valid_citations=validation["valid"],
            invalid_citations=invalid_ids,
            uncited_claim_warning=validation["uncited_claim_warning"],
            abstained=model_abstained,
            rag_enabled=True,
            retrieval=retrieval,
            safety_flags=safety_flags,
            model=self.model,
            latency_ms=latency_ms,
            prompt=prompt,
            warnings=warnings,
        )

    def _answer_baseline(
        self,
        question: str,
        *,
        prediction_context: Mapping[str, Any] | None,
        safety_flags: list[str],
        safety_warnings: list[str],
        started: float,
    ) -> AssistantResult:
        prompt = build_baseline_prompt(
            question, prediction_context=prediction_context
        )
        raw_answer = self._generate(prompt)
        answer_text = (
            raw_answer
            if raw_answer.lstrip().startswith("[RAG-DISABLED")
            else BASELINE_BANNER + raw_answer
        )

        # No evidence was retrieved, so every citation is necessarily invalid.
        validation = validate_citations(raw_answer, [])
        warnings = [
            "RAG_DISABLED_BASELINE: no evidence was retrieved. This output is a "
            "comparison baseline, not clinical advice.",
            *safety_warnings,
        ]
        if validation["cited_ids"]:
            warnings.append(
                "BASELINE_CONTAINS_CITATIONS: no sources were retrieved, so "
                "these citation IDs are invalid: "
                + ", ".join(validation["cited_ids"])
            )
            logger.warning(
                "RAG-off baseline produced citations with no evidence: %s",
                ", ".join(validation["cited_ids"]),
            )
        if validation["uncited_claim_warning"]:
            warnings.append(
                "BASELINE_UNCITED_CLAIMS: the baseline answer contains clinical "
                "statements without evidence support."
            )

        model_abstained = bool(_ABSTENTION_MARKER_RE.match(raw_answer))
        flags = ["rag_disabled_baseline", *safety_flags]
        if model_abstained:
            flags.append("llm_abstained")

        latency_ms = self._latency_ms(started)
        logger.info(
            "RAG-off baseline: question=%r cited=%d abstained=%s latency_ms=%.2f",
            question[:120],
            len(validation["cited_ids"]),
            model_abstained,
            latency_ms,
        )
        return AssistantResult(
            answer=answer_text,
            cited_ids=validation["cited_ids"],
            valid_citations=validation["valid"],
            invalid_citations=validation["invalid"],
            uncited_claim_warning=validation["uncited_claim_warning"],
            abstained=model_abstained,
            rag_enabled=False,
            retrieval=None,
            safety_flags=flags,
            model=self.model,
            latency_ms=latency_ms,
            prompt=prompt,
            warnings=warnings,
        )
