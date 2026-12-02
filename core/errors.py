"""Typed exceptions shared across SKIN-FUSE Net modules."""

from __future__ import annotations


class SkinFuseError(Exception):
    """Base class for all application-level SKIN-FUSE errors."""

    code = "skinfuse_error"


class AssetMissingError(SkinFuseError):
    """A required model, schema, corpus, or configuration asset is absent.

    Callers must surface this as a blocked/pending state. They must never
    substitute random weights, invented metadata, or fabricated predictions.
    """

    code = "asset_missing"


class ValidationError(SkinFuseError):
    """User input or an intermediate value failed validation."""

    code = "validation_error"


class RetrievalError(SkinFuseError):
    """The retrieval index could not be loaded or queried."""

    code = "retrieval_error"


class LLMError(SkinFuseError):
    """The local LLM provider failed or returned an unusable response."""

    code = "llm_error"


class CitationError(SkinFuseError):
    """A citation could not be validated against retrieved evidence."""

    code = "citation_error"
