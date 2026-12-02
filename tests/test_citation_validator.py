"""Citation extraction and validation tests (mechanical, no clinical claims)."""

from __future__ import annotations

import pytest


@pytest.fixture
def validator(module_loader):
    return module_loader("rag.citation_validator")


def test_citation_regex_matches_contract_ids(validator):
    pattern = validator.CITATION_RE
    assert pattern.search("evidence [D01-P03-C02] supports this")
    assert pattern.search("[D123-P45-C06]")
    assert not pattern.search("[D1-P3-C2]")
    assert not pattern.search("D01-P03-C02")


def test_extract_citations_returns_ids_in_order(validator):
    text = "First [D01-P03-C02], second [D02-P01-C01]."
    assert validator.extract_citations(text) == ["D01-P03-C02", "D02-P01-C01"]
    assert validator.extract_citations("no citations here") == []


def test_validate_all_valid_citations(validator):
    allowed = {"D01-P03-C02", "D02-P01-C01"}
    text = "Claim one [D01-P03-C02]. Claim two [D02-P01-C01]."

    result = validator.validate_citations(text, allowed)

    assert set(result["cited_ids"]) == allowed
    assert set(result["valid"]) == allowed
    assert result["invalid"] == []
    assert result["uncited_claim_warning"] is False


def test_validate_rejects_unknown_citation(validator):
    allowed = {"D01-P03-C02"}
    text = "Supported [D01-P03-C02] but invented [D99-P99-C99]."

    result = validator.validate_citations(text, allowed)

    assert "D01-P03-C02" in result["valid"]
    assert "D99-P99-C99" in result["invalid"]
    assert "D99-P99-C99" not in result["valid"]


def test_validate_handles_duplicate_citations(validator):
    allowed = {"D01-P03-C02"}
    text = "Again [D01-P03-C02] and again [D01-P03-C02]."

    result = validator.validate_citations(text, allowed)

    assert set(result["valid"]) == {"D01-P03-C02"}
    assert result["invalid"] == []
    # Duplicates must not be reported as multiple distinct valid sources.
    assert len(result["valid"]) == len(set(result["valid"]))


def test_validate_flags_uncited_claim(validator):
    result = validator.validate_citations(
        "This sentence makes a factual claim with no source marker.", set()
    )
    assert result["cited_ids"] == []
    assert result["valid"] == []
    assert result["invalid"] == []
    assert result["uncited_claim_warning"] is True


def test_validate_accepts_list_of_allowed_ids(validator):
    result = validator.validate_citations("Claim [D01-P03-C02].", ["D01-P03-C02"])
    assert result["valid"] == ["D01-P03-C02"]
    assert result["invalid"] == []
    assert result["uncited_claim_warning"] is False


def test_invalid_only_citation_keeps_lists_consistent(validator):
    result = validator.validate_citations("Bad [D09-P09-C09].", {"D01-P03-C02"})
    assert result["valid"] == []
    assert result["invalid"] == ["D09-P09-C09"]
    assert "D09-P09-C09" not in result["valid"]
