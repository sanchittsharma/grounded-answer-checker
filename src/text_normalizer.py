"""Deterministic text normalization and tokenization utilities."""

from __future__ import annotations

import re

# Common English stopwords excluded from content-token overlap checks.
# Negation words (not, no, never, cannot, etc.) are intentionally excluded
# from this set so they are never silently discarded.
STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "being",
        "but",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "for",
        "from",
        "had",
        "has",
        "have",
        "he",
        "her",
        "hers",
        "him",
        "his",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "may",
        "might",
        "must",
        "of",
        "on",
        "or",
        "our",
        "ours",
        "shall",
        "she",
        "should",
        "so",
        "such",
        "than",
        "that",
        "the",
        "their",
        "theirs",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "to",
        "us",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "will",
        "with",
        "would",
        "you",
        "your",
        "yours",
    }
)

NEGATION_TOKENS: frozenset[str] = frozenset(
    {
        "no",
        "not",
        "never",
        "none",
        "neither",
        "nor",
        "cannot",
        "without",
        "unable",
    }
)

# Expand common negative contractions before punctuation stripping so negation
# is preserved as an explicit token.
_CONTRACTION_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bcan't\b", re.IGNORECASE), "cannot"),
    (re.compile(r"\bwon't\b", re.IGNORECASE), "will not"),
    (re.compile(r"\bshan't\b", re.IGNORECASE), "shall not"),
    (re.compile(r"\bain't\b", re.IGNORECASE), "is not"),
    (re.compile(r"\b([a-z]+)n't\b", re.IGNORECASE), r"\1 not"),
)

_WHITESPACE_RE = re.compile(r"\s+")
# Match words, percentages, decimals, and currency-prefixed numbers.
_TOKEN_RE = re.compile(r"\d+(?:\.\d+)?%?|[a-z]+")
_NUMBER_RE = re.compile(r"\b\d+(?:\.\d+)?%?")


def normalize_whitespace(text: str) -> str:
    """Collapse repeated whitespace to single spaces and strip ends."""
    return _WHITESPACE_RE.sub(" ", text).strip()


def expand_negation_contractions(text: str) -> str:
    """Expand negative English contractions (e.g., can't -> cannot)."""
    result = text
    for pattern, replacement in _CONTRACTION_PATTERNS:
        result = pattern.sub(replacement, result)
    return result


def normalize_text(text: str) -> str:
    """Normalize text for deterministic comparison.

    Lowercases text, expands negative contractions, strips non-essential
    punctuation (preserving decimal points and percent signs on numbers),
    and collapses whitespace.
    """
    expanded = expand_negation_contractions(text.lower())
    # Normalize curly apostrophes/quotes to ASCII before tokenizing.
    expanded = expanded.replace("\u2019", "'").replace("\u2018", "'")
    tokens = _TOKEN_RE.findall(expanded)
    return " ".join(tokens)


def stem_token(token: str) -> str:
    """Apply lightweight deterministic suffix stripping for common English inflections."""
    if len(token) <= 3 or token[0].isdigit():
        return token

    if token.endswith("ies") and len(token) > 4:
        return token[:-3] + "y"
    if token.endswith("ing") and len(token) > 5:
        stem = token[:-3]
        if len(stem) >= 2 and stem[-1] == stem[-2]:
            return stem[:-1]
        return stem
    if token.endswith("ed") and len(token) > 4:
        stem = token[:-2]
        if len(stem) >= 2 and stem[-1] == stem[-2]:
            return stem[:-1]
        return stem
    if token.endswith("es") and len(token) > 4:
        return token[:-2]
    if token.endswith("s") and not token.endswith("ss") and len(token) > 3:
        return token[:-1]
    return token


def tokenize(text: str) -> list[str]:
    """Return normalized tokens from text."""
    expanded = expand_negation_contractions(text.lower())
    return _TOKEN_RE.findall(expanded)


def extract_content_tokens(text: str) -> set[str]:
    """Extract stemmed content tokens, excluding stopwords and pure negation markers."""
    tokens = tokenize(text)
    return {
        stem_token(tok)
        for tok in tokens
        if tok not in STOPWORDS and tok not in NEGATION_TOKENS
    }


def extract_numbers(text: str) -> set[str]:
    """Extract numeric tokens (including decimals and percentages) from text."""
    return set(_NUMBER_RE.findall(text.lower()))


def has_negation(text: str) -> bool:
    """Return True if the text contains an explicit negation marker."""
    tokens = tokenize(text)
    return any(tok in NEGATION_TOKENS for tok in tokens)

