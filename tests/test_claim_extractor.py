"""Tests for deterministic claim extraction and compound-clause splitting."""

from __future__ import annotations

import pytest

from src.claim_extractor import extract_claims, split_compound_claim


def test_extract_claims_multiple_sentences() -> None:
    text = (
        "Customers can return products within 30 days. "
        "Refunds are processed within 5 business days."
    )
    claims = extract_claims(text)
    assert claims == [
        "Customers can return products within 30 days.",
        "Refunds are processed within 5 business days.",
    ]


def test_extract_claims_normalizes_whitespace_and_ignores_empty_fragments() -> None:
    text = "   Customers   can return products.   \n\n  ...  \t Refunds take 5 days!  "
    claims = extract_claims(text)
    assert claims == [
        "Customers can return products.",
        "Refunds take 5 days!",
    ]


def test_extract_claims_preserves_decimals_and_abbreviations() -> None:
    text = (
        "Shipping costs $19.99 in the U.S. for standard delivery. "
        "Orders arrive in 3.5 days."
    )
    claims = extract_claims(text)
    assert claims == [
        "Shipping costs $19.99 in the U.S. for standard delivery.",
        "Orders arrive in 3.5 days.",
    ]


def test_split_compound_claim_splits_substantive_clauses() -> None:
    claim = (
        "Customers can return products within 30 days of purchase "
        "and receive a full refund within 5 business days."
    )
    parts = split_compound_claim(claim)
    assert parts == [
        "Customers can return products within 30 days of purchase",
        "receive a full refund within 5 business days.",
    ]


def test_split_compound_claim_preserves_noun_phrases() -> None:
    claim = "Customers must accept our terms and conditions."
    parts = split_compound_claim(claim)
    assert parts == [claim]


@pytest.mark.parametrize("bad_input", ["", "   \n\t  ", "... --- !!!"])
def test_extract_claims_rejects_empty_or_punctuation_only(bad_input: str) -> None:
    with pytest.raises(ValueError):
        extract_claims(bad_input)


def test_extract_claims_rejects_non_string() -> None:
    with pytest.raises(TypeError):
        extract_claims(None)  # type: ignore[arg-type]

