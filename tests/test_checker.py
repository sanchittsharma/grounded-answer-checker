"""Tests for the grounded verification engine and mandatory examples."""

from __future__ import annotations

import json

import pytest

from examples.sample_cases import SAMPLE_CASES
from main import main as cli_main
from src.checker import (
    NOT_SUPPORTED,
    PARTIALLY_SUPPORTED,
    SUPPORTED,
    check_answer,
)


def test_tc01_fully_supported_claim() -> None:
    ref = "Customers can return products within 30 days of purchase."
    ans = "Customers can return products within 30 days of purchase."
    result = check_answer(ref, ans)

    assert result["overall_status"] == SUPPORTED
    assert result["total_claims"] == 1
    assert result["supported_count"] == 1
    assert result["not_supported_count"] == 0
    assert result["partially_supported_count"] == 0
    claim = result["claims"][0]
    assert claim["verdict"] == SUPPORTED
    assert claim["evidence"] == ref
    assert claim["unsupported_portion"] is None
    assert claim["reason"]


def test_tc02_completely_unsupported_claim() -> None:
    ref = "Customers can return products within 30 days of purchase."
    ans = "Customers receive a 50% discount on their next purchase."
    result = check_answer(ref, ans)

    assert result["overall_status"] == NOT_SUPPORTED
    assert result["total_claims"] == 1
    assert result["not_supported_count"] == 1
    claim = result["claims"][0]
    assert claim["verdict"] == NOT_SUPPORTED
    assert claim["evidence"] is None
    assert claim["unsupported_portion"] == ans


def test_tc03_partially_supported_compound_claim() -> None:
    ref = "Customers can return products within 30 days of purchase."
    ans = (
        "Customers can return products within 30 days of purchase "
        "and receive a full refund within 5 business days."
    )
    result = check_answer(ref, ans)

    assert result["overall_status"] == PARTIALLY_SUPPORTED
    assert result["total_claims"] == 1
    assert result["partially_supported_count"] == 1
    claim = result["claims"][0]
    assert claim["verdict"] == PARTIALLY_SUPPORTED
    assert claim["evidence"] == ref
    assert claim["unsupported_portion"] is not None
    assert "5 business days" in claim["unsupported_portion"]


@pytest.mark.parametrize("empty_ref", ["", "   \n\t  ", "..."])
def test_tc04_empty_reference_raises_validation_error(empty_ref: str) -> None:
    with pytest.raises(ValueError):
        check_answer(empty_ref, "Customers can return products.")


@pytest.mark.parametrize("empty_ans", ["", "   \n\t  ", "---"])
def test_tc05_empty_answer_raises_validation_error(empty_ans: str) -> None:
    with pytest.raises(ValueError):
        check_answer("Customers can return products.", empty_ans)


def test_tc06_capitalization_difference() -> None:
    ref = "Customers can return products within 30 days of purchase."
    ans = "CUSTOMERS CAN RETURN PRODUCTS WITHIN 30 DAYS OF PURCHASE."
    result = check_answer(ref, ans)
    assert result["claims"][0]["verdict"] == SUPPORTED


def test_tc07_extra_whitespace() -> None:
    ref = "Customers can return products within 30 days of purchase."
    ans = "  Customers   can   return\nproducts   within 30   days of purchase.  "
    result = check_answer(ref, ans)
    assert result["claims"][0]["verdict"] == SUPPORTED


def test_tc08_different_numerical_value_fails() -> None:
    ref = "Refunds are processed within 10 business days."
    ans = "Refunds are processed within 5 business days."
    result = check_answer(ref, ans)

    claim = result["claims"][0]
    assert claim["verdict"] == NOT_SUPPORTED
    assert "5" in claim["reason"]


def test_tc09_multiple_claims_mixed_verdicts() -> None:
    ref = "Customers can return products within 30 days of purchase."
    ans = (
        "Customers can return products within 30 days of purchase. "
        "Refunds are processed within 5 business days."
    )
    result = check_answer(ref, ans)

    assert result["overall_status"] == PARTIALLY_SUPPORTED
    assert result["total_claims"] == 2
    assert result["supported_count"] == 1
    assert result["not_supported_count"] == 1
    assert result["claims"][0]["verdict"] == SUPPORTED
    assert result["claims"][1]["verdict"] == NOT_SUPPORTED


def test_negation_is_not_ignored() -> None:
    ref = "Customers can return products within 30 days of purchase."
    for negated_answer in (
        "Customers cannot return products within 30 days of purchase.",
        "Customers can't return products within 30 days of purchase.",
        "Customers are not able to return products within 30 days of purchase.",
    ):
        result = check_answer(ref, negated_answer)
        assert result["claims"][0]["verdict"] == NOT_SUPPORTED
        assert "negation" in result["claims"][0]["reason"].lower()


def test_keyword_overlap_alone_does_not_pass() -> None:
    ref = "Customers can return products within 30 days of purchase."
    ans = "Customers receive free lifetime warranty replacement for broken products."
    result = check_answer(ref, ans)
    assert result["claims"][0]["verdict"] == NOT_SUPPORTED


def test_non_string_inputs_raise_type_error() -> None:
    with pytest.raises(TypeError):
        check_answer(123, "Customers can return products.")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        check_answer("Customers can return products.", None)  # type: ignore[arg-type]


def test_mandatory_sample_cases() -> None:
    for case in SAMPLE_CASES:
        result = check_answer(case["reference"], case["answer"])
        assert result["claims"][0]["verdict"] == case["expected_verdict"]


def test_tc10_cli_missing_reference_file(
    tmp_path: object, capsys: pytest.CaptureFixture[str]
) -> None:
    from pathlib import Path

    assert isinstance(tmp_path, Path)
    ans_file = tmp_path / "answer.txt"
    ans_file.write_text("Customers can return products.", encoding="utf-8")
    missing_ref = tmp_path / "does_not_exist.txt"

    exit_code = cli_main(["--reference", str(missing_ref), "--answer", str(ans_file)])
    captured = capsys.readouterr()

    assert exit_code == 1
    assert "Reference file not found" in captured.err
    assert captured.out == ""


def test_cli_valid_execution_and_json_output(
    tmp_path: object, capsys: pytest.CaptureFixture[str]
) -> None:
    from pathlib import Path

    assert isinstance(tmp_path, Path)
    ref_file = tmp_path / "reference.txt"
    ans_file = tmp_path / "answer.txt"
    ref_file.write_text(
        "Customers can return products within 30 days of purchase.", encoding="utf-8"
    )
    ans_file.write_text(
        "Customers can return products within 30 days of purchase.", encoding="utf-8"
    )

    exit_code = cli_main(
        ["--reference", str(ref_file), "--answer", str(ans_file), "--json"]
    )
    captured = capsys.readouterr()

    assert exit_code == 0
    assert captured.err == ""
    payload = json.loads(captured.out)
    assert payload["overall_status"] == SUPPORTED
    assert payload["total_claims"] == 1


def test_large_multi_paragraph_policy_document_with_lists_and_semicolons() -> None:
    large_ref = """
    Acme Corp Return & Refund Policy (Effective 2026)

    1. Standard Returns: Customers can return unopened products within 30 days of purchase for a full refund.
    2. Opened Electronics: Opened electronics may be returned within 14 days, subject to a 15% restocking fee.
    3. Non-Returnable Items: Gift cards, downloadable software, and final-sale items cannot be returned.
    4. Return Shipping: Standard return shipping costs $7.99 in the U.S. unless the item arrived damaged or defective.
    5. Refund Processing: Approved refunds are processed within 10 business days; gift cards cannot be redeemed for cash.
    """
    ans = """
    1. Customers can return unopened products within 30 days of purchase.
    2. Opened electronics can be returned within 14 days and refunds are processed within 5 business days.
    3. Gift cards can be returned for a full refund.
    4. Standard return shipping costs $7.99 in the U.S.
    5. Approved refunds are processed within 10 business days.
    """
    result = check_answer(large_ref, ans)

    assert result["total_claims"] == 5
    assert result["overall_status"] == PARTIALLY_SUPPORTED
    assert result["supported_count"] == 3
    assert result["partially_supported_count"] == 1
    assert result["not_supported_count"] == 1

    assert result["claims"][0]["verdict"] == SUPPORTED
    assert result["claims"][1]["verdict"] == PARTIALLY_SUPPORTED
    assert result["claims"][2]["verdict"] == NOT_SUPPORTED
    assert "negation" in result["claims"][2]["reason"].lower()
    assert result["claims"][3]["verdict"] == SUPPORTED
    assert result["claims"][4]["verdict"] == SUPPORTED


