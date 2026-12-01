"""Command-line interface for the Grounded Answer Checker."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from src.checker import VerificationResult, check_answer


def _read_text_file(file_path: Path, label: str) -> str:
    """Read a UTF-8 plain-text file and raise readable errors on failure."""
    if not file_path.exists():
        raise FileNotFoundError(f"{label} file not found: '{file_path}'")
    if file_path.is_dir():
        raise IsADirectoryError(f"{label} path is a directory, not a file: '{file_path}'")

    try:
        return file_path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(
            f"{label} file is not valid UTF-8 plain text: '{file_path}'"
        ) from exc
    except OSError as exc:
        raise OSError(f"Unable to read {label.lower()} file '{file_path}': {exc}") from exc


def format_text_report(result: VerificationResult) -> str:
    """Format a VerificationResult into human-readable terminal output."""
    lines: list[str] = ["GROUNDING VERIFICATION RESULTS", ""]

    for idx, item in enumerate(result["claims"], start=1):
        lines.append(f"Claim {idx}:")
        lines.append(item["claim"])
        lines.append("")
        lines.append(f"Verdict: {item['verdict']}")
        lines.append(f"Reason: {item['reason']}")
        if item["evidence"] is not None:
            lines.append(f"Evidence: {item['evidence']}")
        if item["unsupported_portion"] is not None and item["verdict"] == "PARTIALLY_SUPPORTED":
            lines.append(f"Unsupported portion: {item['unsupported_portion']}")
        lines.append("")

    lines.append("SUMMARY")
    lines.append("")
    lines.append(f"Overall status: {result['overall_status']}")
    lines.append(f"Total claims: {result['total_claims']}")
    lines.append(f"Supported: {result['supported_count']}")
    lines.append(f"Not supported: {result['not_supported_count']}")
    lines.append(f"Partially supported: {result['partially_supported_count']}")

    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser."""
    parser = argparse.ArgumentParser(
        description="Verify claims in an AI-generated answer against a reference document."
    )
    parser.add_argument(
        "--reference",
        required=True,
        type=Path,
        help="Path to the plain-text reference document.",
    )
    parser.add_argument(
        "--answer",
        required=True,
        type=Path,
        help="Path to the plain-text AI-generated answer.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Output verification results as JSON.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning process exit code (0 on success, 1 on error)."""
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        reference_text = _read_text_file(args.reference, "Reference")
        answer_text = _read_text_file(args.answer, "Answer")
        result = check_answer(reference_text, answer_text)
    except (FileNotFoundError, IsADirectoryError, ValueError, TypeError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.as_json:
        print(json.dumps(result, indent=2))
    else:
        print(format_text_report(result))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

