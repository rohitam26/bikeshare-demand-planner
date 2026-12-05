# Security & Repository Hygiene Checklist

| Check | Status | Verification Evidence |
|---|---|---|
| `.env` and secret files excluded in `.gitignore` | `VERIFIED` | `.gitignore` excludes `.env`, `.env.*` (except `.env.example`), `*.pem`, `*.key` |
| `.env.example` contains only non-sensitive dummy defaults | `VERIFIED` | Inspected `.env.example`; contains only `MOBILITY_*` paths/seed/log level |
| Raw dataset and binary checkpoints excluded from Git | `VERIFIED` | `data/raw/*`, `data/processed/*`, `*.joblib`, `*.parquet` excluded |
| Automated secret & hygiene scan across all tracked files | `VERIFIED` | `uv run python scripts/security_audit.py` -> 0 secrets, `git diff --check` clean |
| GitHub Actions CI uses least-privilege permissions | `VERIFIED` | `.github/workflows/ci.yml` sets `permissions: contents: read` |
| Third-party GitHub Actions pinned cleanly (`actions/checkout@v4`, `astral-sh/setup-uv@v4`) | `VERIFIED` | Inspected `.github/workflows/ci.yml` |
| Zero hardcoded credentials or local absolute paths in `src/`, `app/`, `scripts/` | `VERIFIED` | Centralized `ProjectConfig` in `src/mobility_demand/config.py` |
