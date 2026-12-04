"""Automated repository security, secret-scanning, and hygiene audit."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("AWS Access Key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("GitHub Token", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b")),
    ("GitHub Fine-Grained PAT", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b")),
    ("OpenAI / Anthropic Key", re.compile(r"\bsk-[A-Za-z0-9]{20,}\b")),
    ("Private Key Header", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----")),
    ("Hardcoded Bearer Token", re.compile(r"Authorization:\s*Bearer\s+[A-Za-z0-9\-._~+/]+=*")),
)

FORBIDDEN_TRACKED_SUFFIXES: tuple[str, ...] = (
    ".env",
    ".pem",
    ".key",
    ".p12",
    ".pfx",
    ".joblib",
    ".pkl",
)


def run_security_audit(repo_root: Path) -> int:
    """Scan all Git-tracked files for secret patterns, forbidden files, and whitespace issues."""
    tracked_raw = subprocess.check_output(
        ["git", "ls-files"], cwd=repo_root, text=True
    ).splitlines()

    findings: list[str] = []
    for rel in tracked_raw:
        rel_path = Path(rel)
        if rel_path.name != ".env.example" and (
            rel_path.name == ".env"
            or rel_path.name.startswith(".env.")
            or rel_path.suffix.lower() in FORBIDDEN_TRACKED_SUFFIXES
        ):
            findings.append(f"Forbidden tracked file: {rel}")

        full_path = repo_root / rel_path
        if not full_path.is_file() or full_path.stat().st_size > 2_000_000:
            continue
        if full_path.suffix.lower() in {".png", ".jpg", ".jpeg", ".gif", ".zip", ".docx"}:
            continue

        content = full_path.read_text(encoding="utf-8", errors="ignore")
        for label, pattern in SECRET_PATTERNS:
            if pattern.search(content):
                findings.append(f"Potential {label} detected in {rel}")

    diff_check = subprocess.run(
        ["git", "diff", "--check"], cwd=repo_root, capture_output=True, text=True
    )
    if diff_check.returncode != 0:
        findings.append(f"git diff --check failed:\n{diff_check.stdout}")

    if findings:
        print("SECURITY AUDIT FAILED:")
        for item in findings:
            print(f"  - {item}")
        return 1

    print(
        f"SECURITY AUDIT PASSED: scanned {len(tracked_raw)} tracked files; 0 secrets or forbidden files found."
    )
    return 0


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    sys.exit(run_security_audit(root))
