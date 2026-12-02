"""Unit tests for core/: settings, typed errors, logging idempotence."""

from __future__ import annotations

import dataclasses
import logging
from pathlib import Path

import pytest


def test_settings_paths_are_absolute():
    from core import settings

    path_fields = (
        "root_dir",
        "data_dir",
        "corpus_path",
        "corpus_manifest_path",
        "corpus_sources_path",
        "raw_corpus_dir",
        "embeddings_cache_path",
        "log_dir",
        "retrieval_log_dir",
        "model_dir",
        "checkpoint_path",
        "metadata_schema_path",
        "decision_threshold_path",
        "evaluation_dir",
    )
    for name in path_fields:
        value = getattr(settings, name)
        assert isinstance(value, Path), f"{name} must be a pathlib.Path"
        assert value.is_absolute(), f"{name} must be absolute, got {value!r}"


def test_settings_root_is_repository_root():
    from core import settings

    assert settings.root_dir == Path(__file__).resolve().parent.parent
    assert (settings.root_dir / "pyproject.toml").exists()


def test_settings_is_frozen():
    from core import settings

    with pytest.raises(dataclasses.FrozenInstanceError):
        settings.top_k = 99  # type: ignore[misc]


def test_settings_contract_defaults_present():
    from core import settings

    assert settings.embedding_model == "all-MiniLM-L6-v2"
    assert settings.top_k == 4
    assert 0.0 < settings.similarity_threshold < 1.0
    assert settings.ollama_model == "llama3.2"
    assert settings.ollama_host.startswith("http")


def test_typed_errors_hierarchy_and_codes():
    from core import (
        AssetMissingError,
        CitationError,
        LLMError,
        RetrievalError,
        SkinFuseError,
        ValidationError,
    )

    for error_type in (
        AssetMissingError,
        CitationError,
        LLMError,
        RetrievalError,
        ValidationError,
    ):
        assert issubclass(error_type, SkinFuseError)
        assert isinstance(error_type.code, str) and error_type.code
        instance = error_type("boom")
        assert str(instance) == "boom"
        assert isinstance(instance, SkinFuseError)

    codes = {
        AssetMissingError.code,
        CitationError.code,
        LLMError.code,
        RetrievalError.code,
        ValidationError.code,
    }
    assert len(codes) == 5, "typed error codes must be distinct"


def test_get_logger_is_namespaced_and_idempotent():
    from core import get_logger

    first = get_logger("test_module")
    second = get_logger("test_module")
    assert first is second
    assert first.name == "skinfuse.test_module"

    same = get_logger("skinfuse.other")
    assert same.name == "skinfuse.other"


def test_configure_logging_is_idempotent_and_does_not_duplicate_handlers():
    from core import configure_logging

    logger = logging.getLogger("skinfuse")
    configure_logging()
    count_after_first = len(logger.handlers)
    configure_logging()
    configure_logging()
    assert len(logger.handlers) == count_after_first
    assert count_after_first >= 1


def test_logger_emits_without_error(caplog):
    from core import get_logger

    logger = get_logger("unit_test")
    with caplog.at_level(logging.INFO, logger="skinfuse.unit_test"):
        logger.info("synthetic smoke message")
    # The root logger is configured with propagate=False, so caplog may not see
    # it; the mechanics assertion is simply that logging does not raise.
    assert logger.level <= logging.INFO or logger.getEffectiveLevel() <= logging.INFO
