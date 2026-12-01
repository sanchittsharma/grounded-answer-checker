"""Deterministic grounded answer verification engine."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TypedDict

from src.claim_extractor import (
    extract_claims,
    extract_sentences,
    split_compound_claim,
)
from src.text_normalizer import (
    extract_content_tokens,
    extract_numbers,
    has_negation,
    normalize_text,
)

SUPPORTED = "SUPPORTED"
NOT_SUPPORTED = "NOT_SUPPORTED"
PARTIALLY_SUPPORTED = "PARTIALLY_SUPPORTED"

# Minimum fraction of a claim's stemmed content tokens that must appear in a
# reference sentence to count as deterministic support.
_MIN_TOKEN_COVERAGE = 0.70
_MIN_CONFLICT_COVERAGE = 0.50


class ClaimResult(TypedDict):
    """Structured verification result for a single extracted claim."""

    claim: str
    verdict: str
    reason: str
    evidence: str | None
    unsupported_portion: str | None


class VerificationResult(TypedDict):
    """Structured verification result for an entire AI-generated answer."""

    overall_status: str
    total_claims: int
    supported_count: int
    not_supported_count: int
    partially_supported_count: int
    claims: list[ClaimResult]


@dataclass(frozen=True)
class _ReferenceSentence:
    """Precomputed representation of a single reference sentence."""

    text: str
    normalized: str
    content_tokens: frozenset[str]
    numbers: frozenset[str]
    negated: bool


@dataclass(frozen=True)
class _ClauseMatch:
    """Internal result of matching a single claim or sub-clause against reference."""

    supported: bool
    evidence: str | None
    failure_reason: str


def _build_reference_index(reference_text: str) -> list[_ReferenceSentence]:
    """Parse and index reference sentences for deterministic comparison."""
    sentences = extract_sentences(reference_text)
    if not sentences:
        raise ValueError("Reference document contains no verifiable content.")

    index: list[_ReferenceSentence] = []
    for sentence in sentences:
        index.append(
            _ReferenceSentence(
                text=sentence,
                normalized=normalize_text(sentence),
                content_tokens=frozenset(extract_content_tokens(sentence)),
                numbers=frozenset(extract_numbers(sentence)),
                negated=has_negation(sentence),
            )
        )
        # Also index semicolon-delimited clauses while keeping the full sentence as evidence
        # so a negated clause after ';' does not mask a positive clause before ';'.
        if ";" in sentence:
            for clause in (part.strip() for part in sentence.split(";")):
                if clause:
                    index.append(
                        _ReferenceSentence(
                            text=sentence,
                            normalized=normalize_text(clause),
                            content_tokens=frozenset(extract_content_tokens(clause)),
                            numbers=frozenset(extract_numbers(clause)),
                            negated=has_negation(clause),
                        )
                    )

    return index


def _validate_inputs(reference_text: str, answer_text: str) -> None:
    """Validate that both inputs are non-empty strings."""
    if not isinstance(reference_text, str):
        raise TypeError("Reference document must be a string.")
    if not isinstance(answer_text, str):
        raise TypeError("Answer text must be a string.")
    if not reference_text.strip():
        raise ValueError("Reference document must not be empty or whitespace-only.")
    if not answer_text.strip():
        raise ValueError("Answer text must not be empty or whitespace-only.")


def _evaluate_clause(
    clause: str,
    reference_index: list[_ReferenceSentence],
) -> _ClauseMatch:
    """Evaluate a single claim or sub-clause against all reference sentences."""
    clause_norm = normalize_text(clause)
    clause_tokens = extract_content_tokens(clause)
    clause_numbers = extract_numbers(clause)
    clause_negated = has_negation(clause)

    if not clause_tokens and not clause_numbers:
        return _ClauseMatch(
            supported=False,
            evidence=None,
            failure_reason="The claim contains no verifiable content terms.",
        )

    best_evidence: str | None = None
    best_coverage = 0.0
    saw_negation_conflict = False
    saw_number_conflict = False
    conflicting_numbers: set[str] = set()

    for ref in reference_index:
        # Exact normalized equality (with matching negation) is immediate support.
        if clause_norm and clause_norm == ref.normalized and clause_negated == ref.negated:
            return _ClauseMatch(
                supported=True,
                evidence=ref.text,
                failure_reason="",
            )

        if clause_tokens:
            overlap = clause_tokens & ref.content_tokens
            coverage = len(overlap) / len(clause_tokens)
            min_required_overlap = min(2, len(clause_tokens))
            has_enough_tokens = len(overlap) >= min_required_overlap
        else:
            coverage = 1.0 if clause_numbers.issubset(ref.numbers) else 0.0
            has_enough_tokens = bool(clause_numbers)

        if coverage >= _MIN_CONFLICT_COVERAGE and clause_negated != ref.negated:
            saw_negation_conflict = True
            continue

        if clause_numbers and not clause_numbers.issubset(ref.numbers):
            if coverage >= _MIN_CONFLICT_COVERAGE:
                saw_number_conflict = True
                conflicting_numbers.update(clause_numbers - ref.numbers)
            continue

        if has_enough_tokens and coverage >= _MIN_TOKEN_COVERAGE:
            if coverage > best_coverage:
                best_coverage = coverage
                best_evidence = ref.text

    if best_evidence is not None:
        return _ClauseMatch(
            supported=True,
            evidence=best_evidence,
            failure_reason="",
        )

    if saw_negation_conflict:
        reason = "The claim's negation conflicts with the reference document."
    elif saw_number_conflict:
        nums = ", ".join(sorted(conflicting_numbers))
        reason = (
            f"Numerical value(s) in the claim ({nums}) are not established "
            "by the matching reference statement."
        )
    else:
        reason = "The reference document does not establish this claim."

    return _ClauseMatch(
        supported=False,
        evidence=None,
        failure_reason=reason,
    )


def _verify_claim(
    claim: str,
    reference_index: list[_ReferenceSentence],
) -> ClaimResult:
    """Verify a single extracted sentence-level claim against the reference index."""
    direct_match = _evaluate_clause(claim, reference_index)
    if direct_match.supported:
        return ClaimResult(
            claim=claim,
            verdict=SUPPORTED,
            reason="The reference document provides supporting evidence for this claim.",
            evidence=direct_match.evidence,
            unsupported_portion=None,
        )

    sub_clauses = split_compound_claim(claim)
    if len(sub_clauses) > 1:
        clause_results = [
            (clause, _evaluate_clause(clause, reference_index))
            for clause in sub_clauses
        ]
        supported_parts = [c for c, res in clause_results if res.supported]
        unsupported_parts = [c for c, res in clause_results if not res.supported]

        if supported_parts and not unsupported_parts:
            unique_evidence = list(
                dict.fromkeys(
                    res.evidence
                    for _, res in clause_results
                    if res.evidence is not None
                )
            )
            return ClaimResult(
                claim=claim,
                verdict=SUPPORTED,
                reason="All parts of the compound claim are supported by the reference document.",
                evidence=" ".join(unique_evidence) if unique_evidence else None,
                unsupported_portion=None,
            )

        if supported_parts and unsupported_parts:
            unique_evidence = list(
                dict.fromkeys(
                    res.evidence
                    for _, res in clause_results
                    if res.evidence is not None
                )
            )
            unsupported_text = "; ".join(unsupported_parts)
            return ClaimResult(
                claim=claim,
                verdict=PARTIALLY_SUPPORTED,
                reason=(
                    f"Part of the claim is supported, but '{unsupported_text}' "
                    "is not established by the reference document."
                ),
                evidence=" ".join(unique_evidence) if unique_evidence else None,
                unsupported_portion=unsupported_text,
            )

    return ClaimResult(
        claim=claim,
        verdict=NOT_SUPPORTED,
        reason=direct_match.failure_reason,
        evidence=None,
        unsupported_portion=claim,
    )


def _compute_overall_status(
    total_claims: int,
    supported_count: int,
    not_supported_count: int,
) -> str:
    """Compute overall answer grounding status from individual claim counts."""
    if supported_count == total_claims:
        return SUPPORTED
    if not_supported_count == total_claims:
        return NOT_SUPPORTED
    return PARTIALLY_SUPPORTED


def check_answer(reference_text: str, answer_text: str) -> VerificationResult:
    """Verify claims in an AI-generated answer against a reference document.

    Uses deterministic text normalization, token coverage, numerical matching,
    and negation parity checks. Does not perform semantic NLI.

    Args:
        reference_text: Plain-text source/reference document.
        answer_text: Plain-text AI-generated answer to verify.

    Returns:
        Structured VerificationResult dictionary containing overall status,
        verdict counts, and per-claim verification details.

    Raises:
        TypeError: If either input is not a string.
        ValueError: If either input is empty, whitespace-only, or contains
            no verifiable content.
    """
    _validate_inputs(reference_text, answer_text)
    reference_index = _build_reference_index(reference_text)
    claims = extract_claims(answer_text)

    claim_results = [_verify_claim(claim, reference_index) for claim in claims]

    supported_count = sum(1 for item in claim_results if item["verdict"] == SUPPORTED)
    not_supported_count = sum(
        1 for item in claim_results if item["verdict"] == NOT_SUPPORTED
    )
    partially_supported_count = sum(
        1 for item in claim_results if item["verdict"] == PARTIALLY_SUPPORTED
    )
    total_claims = len(claim_results)

    return VerificationResult(
        overall_status=_compute_overall_status(
            total_claims=total_claims,
            supported_count=supported_count,
            not_supported_count=not_supported_count,
        ),
        total_claims=total_claims,
        supported_count=supported_count,
        not_supported_count=not_supported_count,
        partially_supported_count=partially_supported_count,
        claims=claim_results,
    )

