"""Self-written example scenarios for the Grounded Answer Checker."""

from __future__ import annotations

import json
from typing import TypedDict

from src.checker import (
    NOT_SUPPORTED,
    PARTIALLY_SUPPORTED,
    SUPPORTED,
    check_answer,
)


class SampleCase(TypedDict):
    """Definition of a self-written verification example."""

    name: str
    reference: str
    answer: str
    expected_verdict: str


SAMPLE_CASES: list[SampleCase] = [
    {
        "name": "Example 1: Fully Supported",
        "reference": "Customers can return products within 30 days of purchase.",
        "answer": "Customers can return products within 30 days of purchase.",
        "expected_verdict": SUPPORTED,
    },
    {
        "name": "Example 2: Not Supported",
        "reference": "Customers can return products within 30 days of purchase.",
        "answer": "Customers receive a 50% discount on their next purchase.",
        "expected_verdict": NOT_SUPPORTED,
    },
    {
        "name": "Example 3: Partially Supported",
        "reference": "Customers can return products within 30 days of purchase.",
        "answer": (
            "Customers can return products within 30 days of purchase "
            "and receive a full refund within 5 business days."
        ),
        "expected_verdict": PARTIALLY_SUPPORTED,
    },
]


def run_examples() -> None:
    """Execute all mandatory example scenarios through check_answer."""
    for case in SAMPLE_CASES:
        result = check_answer(case["reference"], case["answer"])
        print(f"=== {case['name']} (Expected: {case['expected_verdict']}) ===")
        print(json.dumps(result, indent=2))
        print()


if __name__ == "__main__":
    run_examples()

