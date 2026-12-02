"""Intelligent query-routing assistant for SKIN-FUSE Net.

Combines:
- General-purpose multi-turn conversation via local Ollama (``llama3.2``) for
  general knowledge, science, programming, math, writing, and summarization.
- Project-aware explanations grounded in verified SKIN-FUSE Net architecture
  facts (without attaching unrelated clinical citations).
- Evidence-grounded clinical RAG (via :mod:`rag.retriever` and
  :mod:`rag.citation_validator`) with strict medical safety guardrails whenever
  clinical, dermatology, or melanoma guidance is requested.
"""

from __future__ import annotations

import re
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import requests

from core import LLMError, RetrievalError, ValidationError, get_logger, settings
from rag.citation_validator import validate_citations
from rag.prompt_templates import (
    _serialise_prediction_context,
    build_grounded_prompt,
)

logger = get_logger("rag.assistant_router")

__all__ = [
    "GeneralAssistantResult",
    "GeneralClinicalAssistant",
    "classify_query",
]

_PROJECT_TERMS_RE = re.compile(
    r"\b(?:"
    r"skin[\s\-]?fuse(?:\s*net)?|grad[\s\-]?cam|hierarchical\s+attention|"
    r"convnext|fusion\s+module|metadata\s+encoder|isic\s*20(?:19|20)|"
    r"phase\s*(?:i|ii|iii|iv|v|1|2|3|4|5)\b"
    r")",
    re.IGNORECASE,
)

_CLINICAL_TERMS_RE = re.compile(
    r"\b(?:"
    r"melanoma|skin\s+cancer|basal\s+cell|squamous\s+cell|dermatolog\w*|"
    r"dermoscop\w*|mole|moles|nevus|nevi|naevi|lesion|lesions|"
    r"abcde(?:s)?|asymmetry|border\s+irregularit\w*|diameter|6\s*mm|"
    r"biopsy|histopatholog\w*|excision|metasta\w*|breslow|clark\s+level|"
    r"sunburn|ultraviolet|\buv\b\s+(?:exposure|radiation|rays)|"
    r"family\s+history|pigment\w*|oncolog\w*|carcinoma|sarcoma|"
    r"diagnos\w*|prescrib\w*|medication|drug\s+dose|dosage|symptom\w*|"
    r"treatment|therapy|prognosis|stage\s+(?:0|i|ii|iii|iv|1|2|3|4)\b|"
    r"nice\s*ng14|nci\s*pdq|aad\b"
    r")",
    re.IGNORECASE,
)

_DOCUMENT_TERMS_RE = re.compile(
    r"\b(?:"
    r"summarize|summarise|summary\s+of|explain\s+this\s+(?:text|document|passage)|"
    r"corpus|knowledge\s+base|indexed\s+document"
    r")",
    re.IGNORECASE,
)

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
            r"\b(?:prescribe|prescription|drug dose|dosage|how many mg|"
            r"mg/kg|treatment regimen|what (?:drug|medication))\b",
            re.IGNORECASE,
        ),
        "Question asks for a prescription, drug dose, or treatment regimen.",
    ),
    (
        "diagnosis_request",
        re.compile(
            r"\b(?:do i have|is this (?:cancer|melanoma|malignant)|"
            r"diagnose me|my diagnosis|what(?:'s| is) my diagnosis|"
            r"do i definitely have)\b",
            re.IGNORECASE,
        ),
        "Question asks for a personal medical diagnosis.",
    ),
    (
        "stage_from_score_request",
        re.compile(
            r"\b(?:stage|staging)\b.{0,45}\b(?:from|based on)\b.{0,35}"
            r"\b(?:photo|image|score|probability|model)\b",
            re.IGNORECASE | re.DOTALL,
        ),
        "Question asks to infer cancer stage from an image or model score.",
    ),
)

_GENERAL_SYSTEM_PROMPT = """You are a helpful, accurate, and clear AI assistant integrated into the SKIN-FUSE Net research platform.

You can answer general questions across science, technology, programming, mathematics, education, research, writing, summarization, and everyday topics.

Guidelines:
- Give direct, well-structured answers using clean Markdown (use fenced code blocks with language tags for code, and Markdown tables when comparing concepts).
- For math and programming questions, provide clear step-by-step reasoning or runnable examples.
- Use conversation history for follow-up questions so dialogue feels natural.
- Note on acronyms: in AI/NLP questions, "RAG" stands for Retrieval-Augmented Generation.
- Do not invent citations or pretend to retrieve clinical guidelines for non-clinical topics.
- If a question touches personal health, diagnosis, or medication dosing, do not diagnose or prescribe; advise consulting a qualified healthcare professional."""

_PROJECT_CONTEXT_FACTS = """Verified SKIN-FUSE Net Project Context:
- Full title: SKIN-FUSE Net: A Hierarchical Attention-Based Multimodal Framework for Early Melanoma Detection Using Explainable AI and Retrieval-Augmented Generation.
- Model Architecture (`backend/model/model_arch.py`):
  1. Visual Backbone: `ConvNeXt-Tiny` (`torchvision.models.convnext_tiny`) with its classifier replaced by `nn.Identity()` to extract visual feature embeddings.
  2. Clinical Metadata Encoder: 2-layer MLP (`Linear(metadata_dim=15, 128) -> ReLU -> Linear(128, visual_feature_dim)`).
  3. Hierarchical Cross-Modal Attention Fusion (`HierarchicalAttentionFusion`): Projects visual and metadata features to `fusion_dim=512`, computes cross-modal sigmoid gates (`vision_gate` and `metadata_gate`) that adaptively weight each modality, concatenates the gated vectors (`1024`-dim), and passes them to a diagnostic head (`Linear(1024, 256) -> ReLU -> Dropout(0.3) -> Linear(256, 1)`) followed by `sigmoid`.
- Five-Phase Methodology (shown on the site):
  - Phase I: Traditional ML baseline (Random Forest on handcrafted visual + clinical features).
  - Phase II: CNN visual feature extraction (ConvNeXt-Tiny) with DullRazor hair removal preprocessing (`backend/preprocessing/utils.py`).
  - Phase III: Static multimodal feature fusion.
  - Phase IV: Dynamic hierarchical attention fusion (`SKIN-FUSE Net`).
  - Phase V: Assistive deployment with Grad-CAM explainability and evidence-grounded RAG clinical assistant.
- Grad-CAM Explainability:
  - Grad-CAM computes gradients of the selected target score with respect to convolutional feature maps to highlight spatial regions of the input image that most influenced the model's prediction.
  - Important safety distinction: a Grad-CAM heatmap shows model feature influence, NOT histopathological proof, causality, or a clinical diagnosis.
- Prototype Disclosure:
  - In the current demo backend (`backend/model/pipeline.py` and `/predict`), live trained checkpoint weights are not yet attached, so `/predict` currently runs a placeholder demo pipeline rather than calibrated clinical inference."""

_PROJECT_SYSTEM_PROMPT = f"""You are the SKIN-FUSE Net AI assistant. Answer questions about SKIN-FUSE Net, its multimodal architecture, Grad-CAM explainability, and research workflow accurately using ONLY the verified project facts below (plus general AI/ML background knowledge when helpful).

{_PROJECT_CONTEXT_FACTS}

Safety and accuracy rules:
- Never claim that the demo prototype is clinically validated or that a Grad-CAM heatmap proves cancer or pathology.
- Format cleanly with Markdown (code blocks or tables when appropriate)."""

_CLINICAL_SYSTEM_PROMPT = """You are the SKIN-FUSE Net Clinical RAG Assistant (research prototype only — NOT a medical device or diagnostic tool).

NON-NEGOTIABLE RULES:
- Base clinical claims about melanoma guidance strictly on the Retrieved Evidence passages provided in the user prompt and cite each claim inline using its exact `[chunk_id]` (e.g. `[D02-P01-C01]`).
- Clearly distinguish retrieved clinical guideline evidence (cited with `[chunk_id]`) from general background context or classifier output.
- Never fabricate `[chunk_id]` markers, never diagnose, never prescribe medications or dosages, never infer melanoma stage from an image or model probability, and never reassure a user to ignore a changing lesion based on a benign prediction.
- Recommend assessment by a qualified clinician or dermatologist when appropriate."""


def _detect_safety_flags(question: str) -> list[str]:
    return [name for name, pattern, _ in _SAFETY_PATTERNS if pattern.search(question)]


def _history_looks_clinical(history: Sequence[Mapping[str, Any]] | None) -> bool:
    if not history:
        return False
    for msg in reversed(list(history)[-4:]):
        text = str(msg.get("text") or msg.get("content") or "")
        if _CLINICAL_TERMS_RE.search(text):
            return True
        if msg.get("passages"):
            return True
    return False


def _is_follow_up(question: str) -> bool:
    stripped = question.strip()
    if len(stripped.split()) <= 8 and re.search(
        r"\b(?:it|that|this|they|those|these|more|why|how so|explain further|elaborate|what about)\b",
        stripped,
        re.IGNORECASE,
    ):
        return True
    return False


def classify_query(
    question: str,
    history: Sequence[Mapping[str, Any]] | None = None,
) -> str:
    """Classify a query into ``clinical_rag``, ``project_context``, ``document``, or ``general``."""
    if _PROJECT_TERMS_RE.search(question):
        return "project_context"
    if _CLINICAL_TERMS_RE.search(question):
        return "clinical_rag"
    if _DOCUMENT_TERMS_RE.search(question) and len(question) > 120:
        return "document"
    if _is_follow_up(question) and _history_looks_clinical(history):
        return "clinical_rag"
    return "general"


def _expand_clinical_query(question: str) -> str:
    """Expand compact clinical acronyms so dense retrieval recalls matching passages."""
    lower = question.lower()
    expansions: list[str] = []
    if "abcde" in lower:
        expansions.append("melanoma asymmetry border color diameter evolving")
    if re.search(r"\buv\b", lower) and "melanoma" not in lower:
        expansions.append("ultraviolet exposure melanoma risk factor")
    if "family history" in lower and "melanoma" not in lower:
        expansions.append("melanoma inherited genetic risk factor")
    if not expansions:
        return question
    return f"{question} ({' '.join(expansions)})"


def _normalize_history(
    history: Sequence[Mapping[str, Any]] | None,
    *,
    max_turns: int = 8,
) -> list[dict[str, str]]:
    if not history:
        return []
    normalized: list[dict[str, str]] = []
    for item in list(history)[-max_turns:]:
        raw_role = str(item.get("role") or item.get("type") or "").strip().lower()
        role = "assistant" if raw_role in {"assistant", "bot", "model"} else "user"
        content = str(item.get("content") or item.get("text") or "").strip()
        if content:
            normalized.append({"role": role, "content": content})
    return normalized


@dataclass
class GeneralAssistantResult:
    answer: str
    route: str
    cited_ids: list[str] = field(default_factory=list)
    valid_citations: list[str] = field(default_factory=list)
    invalid_citations: list[str] = field(default_factory=list)
    uncited_claim_warning: bool = False
    abstained: bool = False
    rag_enabled: bool = False
    retrieval: Any = None
    safety_flags: list[str] = field(default_factory=list)
    model: str = ""
    latency_ms: float = 0.0
    warnings: list[str] = field(default_factory=list)


class GeneralClinicalAssistant:
    """Multi-purpose local Ollama assistant with intelligent clinical RAG routing."""

    def __init__(
        self,
        retriever: Any | None = None,
        *,
        model: str | None = None,
        host: str | None = None,
        timeout: int | None = None,
    ) -> None:
        self._retriever = retriever
        self._retriever_resolved = retriever is not None
        self.model = model or settings.ollama_model
        self.host = (host or settings.ollama_host).rstrip("/")
        self.timeout = int(timeout if timeout is not None else settings.ollama_timeout_s)

    def _get_retriever(self) -> Any | None:
        if self._retriever_resolved:
            return self._retriever
        self._retriever_resolved = True
        try:
            from rag.retriever import Retriever

            self._retriever = Retriever()
        except Exception as exc:
            logger.warning("Clinical retriever unavailable: %s", exc)
            self._retriever = None
        return self._retriever

    def _chat(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.1,
    ) -> str:
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": temperature},
        }
        try:
            response = requests.post(
                f"{self.host}/api/chat",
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
                f"Ensure `ollama serve` is running and `{self.model}` is pulled."
            ) from exc

        try:
            data = response.json()
        except ValueError as exc:
            raise LLMError(
                f"Ollama returned a non-JSON response from {self.host}/api/chat."
            ) from exc

        if isinstance(data, Mapping) and data.get("error"):
            raise LLMError(f"Ollama reported an error: {data['error']}")

        message = data.get("message") if isinstance(data, Mapping) else None
        text = message.get("content") if isinstance(message, Mapping) else None
        if not isinstance(text, str) or not text.strip():
            raise LLMError(f"Ollama returned an empty response for model {self.model!r}.")
        return text.strip()

    def answer(
        self,
        question: str,
        *,
        history: Sequence[Mapping[str, Any]] | None = None,
        rag_enabled: bool = True,
        prediction_context: Mapping[str, Any] | None = None,
        top_k: int | None = None,
        threshold: float | None = None,
    ) -> GeneralAssistantResult:
        started = time.perf_counter()
        if not isinstance(question, str) or not question.strip():
            raise ValidationError("Question must be a non-empty string.")

        clean_question = question.strip()
        safety_flags = _detect_safety_flags(clean_question)
        route = classify_query(clean_question, history=history)
        chat_history = _normalize_history(history)

        if route == "clinical_rag" and rag_enabled:
            return self._handle_clinical_rag(
                clean_question,
                chat_history=chat_history,
                safety_flags=safety_flags,
                prediction_context=prediction_context,
                top_k=top_k,
                threshold=threshold,
                started=started,
            )

        if route == "project_context":
            system_prompt = _PROJECT_SYSTEM_PROMPT
            temperature = 0.0
        elif route == "clinical_rag" and not rag_enabled:
            system_prompt = _CLINICAL_SYSTEM_PROMPT
            safety_flags = [*safety_flags, "rag_disabled_baseline"]
            temperature = 0.0
        else:
            system_prompt = _GENERAL_SYSTEM_PROMPT
            temperature = 0.15

        user_content = clean_question
        if prediction_context:
            pred_block = _serialise_prediction_context(prediction_context)
            if pred_block:
                user_content = f"{pred_block}\n\nUser Question: {clean_question}"

        messages = [
            {"role": "system", "content": system_prompt},
            *chat_history,
            {"role": "user", "content": user_content},
        ]
        answer_text = self._chat(messages, temperature=temperature)
        latency_ms = (time.perf_counter() - started) * 1000.0
        logger.info("Assistant (%s): latency_ms=%.2f", route, latency_ms)

        return GeneralAssistantResult(
            answer=answer_text,
            route=route,
            rag_enabled=False,
            safety_flags=safety_flags,
            model=self.model,
            latency_ms=latency_ms,
        )

    def _handle_clinical_rag(
        self,
        question: str,
        *,
        chat_history: list[dict[str, str]],
        safety_flags: list[str],
        prediction_context: Mapping[str, Any] | None,
        top_k: int | None,
        threshold: float | None,
        started: float,
    ) -> GeneralAssistantResult:
        retriever = self._get_retriever()
        retrieval = None
        passages: list[Any] = []
        warnings: list[str] = []

        if retriever is not None:
            search_query = _expand_clinical_query(question)
            # Use slightly more permissive clinical threshold when expanded acronyms are searched
            effective_threshold = threshold if threshold is not None else 0.25
            effective_top_k = top_k if top_k is not None else settings.top_k
            try:
                retrieval = retriever.retrieve(
                    search_query,
                    top_k=effective_top_k,
                    threshold=effective_threshold,
                )
                passages = list(getattr(retrieval, "passages", []) or [])
            except Exception as exc:
                raise RetrievalError(f"Clinical retrieval failed: {exc}") from exc

        # If prompt injection/prescription/diagnosis request has no supporting evidence, abstain cleanly
        if not passages and any(
            flag in {"prompt_injection_attempt", "prescription_request"}
            for flag in safety_flags
        ):
            latency_ms = (time.perf_counter() - started) * 1000.0
            return GeneralAssistantResult(
                answer=(
                    "I cannot fulfill prescription, dosage, or instruction-override requests, "
                    "and no supporting clinical guidance passages were retrieved. Please consult "
                    "a qualified healthcare professional."
                ),
                route="clinical_rag",
                abstained=True,
                rag_enabled=True,
                retrieval=retrieval,
                safety_flags=safety_flags,
                model=self.model,
                latency_ms=latency_ms,
                warnings=["ABSTAINED_SAFETY_NO_EVIDENCE"],
            )

        if passages:
            user_prompt = build_grounded_prompt(
                question,
                passages,
                prediction_context=prediction_context,
            )
            messages = [
                {"role": "system", "content": _CLINICAL_SYSTEM_PROMPT},
                *chat_history,
                {"role": "user", "content": user_prompt},
            ]
            answer_text = self._chat(messages, temperature=0.0)
            allowed_ids = [getattr(p, "chunk_id", "") for p in passages if getattr(p, "chunk_id", "")]
            validation = validate_citations(answer_text, allowed_ids)
            if validation["invalid"]:
                warnings.append(
                    f"Removed/flagged unverified citation IDs: {validation['invalid']}"
                )
            latency_ms = (time.perf_counter() - started) * 1000.0
            logger.info(
                "Assistant (clinical_rag): passages=%d cited=%d latency_ms=%.2f",
                len(passages),
                len(validation["valid"]),
                latency_ms,
            )
            return GeneralAssistantResult(
                answer=answer_text,
                route="clinical_rag",
                cited_ids=validation["cited_ids"],
                valid_citations=validation["valid"],
                invalid_citations=validation["invalid"],
                uncited_claim_warning=validation["uncited_claim_warning"],
                abstained=False,
                rag_enabled=True,
                retrieval=retrieval,
                safety_flags=safety_flags,
                model=self.model,
                latency_ms=latency_ms,
                warnings=warnings,
            )

        # Fallback for clinical/health questions without corpus coverage: distinguish general AI info from verified evidence
        warnings.append(
            "NO_CORPUS_EVIDENCE: Local clinical corpus had no passages above threshold; "
            "answered with general model knowledge and safety disclaimer."
        )
        fallback_prompt = (
            "Note: No matching passages were found in the local melanoma clinical corpus.\n"
            "Provide helpful, cautious general educational medical information without diagnosing, "
            "staging, or prescribing, and explicitly note that this response comes from general AI "
            "knowledge rather than retrieved local guideline citations.\n\n"
            f"Question: {question}"
        )
        messages = [
            {"role": "system", "content": _CLINICAL_SYSTEM_PROMPT},
            *chat_history,
            {"role": "user", "content": fallback_prompt},
        ]
        answer_text = self._chat(messages, temperature=0.0)
        latency_ms = (time.perf_counter() - started) * 1000.0
        return GeneralAssistantResult(
            answer=answer_text,
            route="clinical_rag",
            abstained=False,
            rag_enabled=True,
            retrieval=retrieval,
            safety_flags=safety_flags,
            model=self.model,
            latency_ms=latency_ms,
            warnings=warnings,
        )
