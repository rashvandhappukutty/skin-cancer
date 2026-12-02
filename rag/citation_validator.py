"""Citation extraction and validation for grounded RAG answers.

The evidence protocol requires every clinical factual claim to carry an inline
``[D{doc}-P{page}-C{chunk}]`` citation that resolves to a retrieved chunk. This
module extracts those IDs and checks them against the IDs returned by the
retriever.

``uncited_claim_warning`` is a deliberately **conservative heuristic**: it looks
for sentences that contain clinical vocabulary but no citation. It is a prompt
to human review, not proof that uncited claims are false or that cited claims
are factually supported. Only a reviewer can verify claim-level support against
the cited passage.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

__all__ = [
    "CITATION_RE",
    "extract_citations",
    "find_uncited_claim_sentences",
    "validate_citations",
]

# Contract format: D{doc:02d}-P{page:02d}-C{chunk:02d}. Doc numbers may be more
# than two digits. Anything else is not treated as a citation.
CITATION_RE = re.compile(r"\[(D\d{2,}-P\d{2,}-C\d{2,})\]")

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")

# Vocabulary that usually indicates a clinical or factual claim. Keep this list
# specific: broad words such as "skin" or "risk" alone create too many false
# positives in safety/disclaimer text.
_CLINICAL_CUE_RE = re.compile(
    r"\b(?:"
    r"melanoma|melanomas|malignan\w*|benign|nevi|nevus|naevi|mole|moles|"
    r"lesion|lesions|skin cancer|dermoscop\w*|dermatolog\w*|"
    r"biopsy|biopsies|histopatholog\w*|excision|metasta\w*|"
    r"abcde|asymmetr\w*|border irregularity|colour variation|color variation|"
    r"diameter|evolution|screening|sunburn|ultraviolet|\buv\b|"
    r"family history|risk factor|risk factors|stage|staging|prognosis|"
    r"referral|pigment\w*|freckl\w*|sunscreen|spf|"
    r"lymph node|lymph nodes|breslow|clark level|ulceration|"
    r"factual|claims?|clinical\s+(?:claim|finding|findings|feature|features)|"
    r"guidelines?\s+(?:recommend|state|suggest|indicate)|"
    r"studies?\s+(?:show|demonstrate|indicate|suggest)"
    r")\b",
    re.IGNORECASE,
)

# Sentences that are safety/scope statements rather than clinical claims. They
# legitimately do not need a citation.
_NON_CLAIM_RE = re.compile(
    r"\b(?:"
    r"not clinical advice|not medical advice|research prototype|"
    r"cannot diagnose|can't diagnose|do not diagnose|"
    r"not a diagnosis|no evidence|insufficient evidence|"
    r"consult|qualified clinician|healthcare professional|"
    r"model output|model prediction|abstain|abstention|"
    r"rag-disabled baseline|rag-disabled|no sources? (?:were|was) retrieved|"
    r"seek (?:medical|clinical) (?:care|attention)|"
    r"this (?:answer|response|information) is (?:for|intended)"
    r")\b",
    re.IGNORECASE,
)


def extract_citations(text: str) -> list[str]:
    """Return citation IDs in first-appearance order, de-duplicated."""
    if not isinstance(text, str) or not text:
        return []
    seen: set[str] = set()
    ordered: list[str] = []
    for match in CITATION_RE.finditer(text):
        chunk_id = match.group(1)
        if chunk_id not in seen:
            seen.add(chunk_id)
            ordered.append(chunk_id)
    return ordered


def _normalise_allowed(allowed_ids: Iterable[str]) -> set[str]:
    if isinstance(allowed_ids, str):
        return {allowed_ids}
    return {str(item) for item in allowed_ids}


def find_uncited_claim_sentences(text: str) -> list[str]:
    """Return sentences that look like uncited clinical claims.

    Conservative by design: a sentence must (a) contain a specific clinical
    cue, (b) have at least three words and 15 characters, (c) contain no
    ``[chunk_id]`` citation, and (d) not read like a safety/disclaimer
    statement. This heuristic does not prove factual support either way.
    """
    if not isinstance(text, str) or not text.strip():
        return []
    suspects: list[str] = []
    for raw in _SENTENCE_SPLIT_RE.split(text):
        sentence = re.sub(r"^[\s>*#\-–—]+", "", raw).strip()
        if len(sentence) < 15 or len(sentence.split()) < 3:
            continue
        if CITATION_RE.search(sentence):
            continue
        if _NON_CLAIM_RE.search(sentence):
            continue
        if not _CLINICAL_CUE_RE.search(sentence):
            continue
        suspects.append(sentence)
    return suspects


def validate_citations(
    text: str,
    allowed_ids: set[str] | list[str] | tuple[str, ...],
) -> dict:
    """Validate citations against the IDs returned by retrieval.

    Returns exactly the contract shape::

        {
            "cited_ids": [...],          # ordered unique IDs found in text
            "valid": [...],              # subset present in allowed_ids
            "invalid": [...],            # IDs not retrieved / not allowed
            "uncited_claim_warning": bool,
        }
    """
    allowed = _normalise_allowed(allowed_ids)
    cited_ids = extract_citations(text)
    valid = [chunk_id for chunk_id in cited_ids if chunk_id in allowed]
    invalid = [chunk_id for chunk_id in cited_ids if chunk_id not in allowed]
    return {
        "cited_ids": cited_ids,
        "valid": valid,
        "invalid": invalid,
        "uncited_claim_warning": bool(find_uncited_claim_sentences(text)),
    }
