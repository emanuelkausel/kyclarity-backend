#!/usr/bin/env python3
"""Fail when privacy-sensitive repository artifacts are present.

The check is intentionally simple and conservative:
- raw document/image binaries are forbidden in git
- known local corpus/output directories are forbidden
- evidence-rich JSON artifacts are forbidden
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_DIR_NAMES = {
    "input files",
    "output files",
    "private_test_data",
    "private-fixtures",
    "private_smoke_results",
    "local_exports",
    "artifacts",
    "debug",
}
FORBIDDEN_SUFFIXES = {
    ".pdf",
    ".png",
    ".jpg",
    ".jpeg",
    ".webp",
    ".bmp",
    ".tif",
    ".tiff",
    ".gif",
    ".docx",
    ".pptx",
}
SAFE_TEXT_FIXTURE_ROOT = Path("tests/fixtures/synthetic_inputs")
SAFE_JSON_ALLOWLIST = {
    Path("tests/fixtures/input_file_cases.json"),
    Path("evals/datasets/extraction_quality_v1.json"),
}
EVIDENCE_JSON_KEYS = {
    "evidence_text",
    "source_file",
    "legacy_id",
    "registration_number",
    "birth_date",
    "date_of_birth",
    "passport_number",
}


def tracked_files() -> list[Path]:
    try:
        result = subprocess.run(
            ["git", "ls-files"],
            cwd=REPO_ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"Unable to enumerate tracked files: {exc}") from exc
    return [Path(line) for line in result.stdout.splitlines() if line.strip()]


def json_contains_forbidden_payload(value: object) -> bool:
    if isinstance(value, dict):
        if any(str(key) in EVIDENCE_JSON_KEYS for key in value):
            return True
        return any(json_contains_forbidden_payload(nested) for nested in value.values())
    if isinstance(value, list):
        return any(json_contains_forbidden_payload(item) for item in value)
    return False


def validate_file(path: Path) -> list[str]:
    issues: list[str] = []
    absolute = REPO_ROOT / path

    if not absolute.exists():
        return issues

    if any(part in FORBIDDEN_DIR_NAMES for part in path.parts):
        issues.append(f"forbidden directory tracked: {path}")

    if path.suffix.lower() in FORBIDDEN_SUFFIXES and not path.is_relative_to(SAFE_TEXT_FIXTURE_ROOT):
        issues.append(f"forbidden document/image type tracked: {path}")

    if path.name == ".env" or (path.name.startswith(".env.") and path.name != ".env.example"):
        issues.append(f"local secret file tracked: {path}")

    if path.suffix.lower() == ".json" and path not in SAFE_JSON_ALLOWLIST:
        try:
            payload = json.loads(absolute.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            return issues
        if json_contains_forbidden_payload(payload):
            issues.append(f"evidence-rich JSON tracked: {path}")

    return issues


def main() -> int:
    problems: list[str] = []
    for path in tracked_files():
        problems.extend(validate_file(path))

    if problems:
        print("Repository hygiene check failed:", file=sys.stderr)
        for problem in sorted(set(problems)):
            print(f"- {problem}", file=sys.stderr)
        return 1

    print("Repository hygiene check passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
