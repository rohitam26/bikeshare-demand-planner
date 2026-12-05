# Reproducibility & Environment Specification

## 1. Environment & Dependency Pinning
- **Python Version:** `>=3.12,<3.13` (verified locally on `Python 3.12.16`, Windows x64).
- **Package Manager & Lockfile:** [`uv`](https://docs.astral.sh/uv/) with locked dependency graph (`uv.lock`) and build metadata (`pyproject.toml`, `hatchling>=1.25.0`).
- **Core Runtime Packages (`pyproject.toml`):** `joblib>=1.4.2`, `matplotlib>=3.9.2`, `numpy>=2.0.2`, `pandas>=2.2.3`, `plotly>=5.24.1`, `pydantic>=2.9.2`, `scikit-learn>=1.5.2`, `shap>=0.46.0`, `statsmodels>=0.14.4`, `streamlit>=1.40.0`.
- **Dev Tooling (`dependency-groups.dev`):** `pytest>=8.3.3`, `ruff>=0.7.4`.
- **Health Check:** `uv pip check` verifies all installed packages are mutually compatible.

## 2. Configuration & Seed Governance
- **Central Configuration (`src/mobility_demand/config.py`):** Immutable `ProjectConfig` dataclass resolves paths relative to repository root and honors optional environment variables (`.env.example`):
  - `MOBILITY_RANDOM_SEED` (default `42`)
  - `MOBILITY_TEST_DAYS` (default `28`)
  - `MOBILITY_LOG_LEVEL` (default `INFO`)
  - `MOBILITY_DATA_RAW_DIR`, `MOBILITY_DATA_PROCESSED_DIR`, `MOBILITY_ARTIFACTS_DIR`, `MOBILITY_REPORTS_DIR`
- **Determinism:** `HistGBRForecaster` passes `random_state=42` to `HistGradientBoostingRegressor` and fixes NumPy sampling (`np.random.default_rng(42)`) when selecting the training-only TreeSHAP background subset. Classical `MSTL(24, 168) + ARIMA(2, 0, 1)` and `SeasonalNaiveBaseline` are deterministic.
- **No Absolute Host Paths:** Runtime code and tests never embed machine-specific absolute paths.

## 3. Clean-Room End-to-End Reproduction Steps

```powershell
# 1. Install locked dependencies (including dev tools)
uv sync --locked --dev

# 2. Acquire raw UCI Bike Sharing dataset into data/raw/
uv run python scripts/download_data.py

# 3. Validate data integrity & schema (writes reports/data_validation.json & processed parquet)
uv run python scripts/validate_data.py

# 4. Run EDA, chronological pre-test tuning, and untouched 28-day evaluation
uv run python scripts/run_eda.py
uv run python scripts/run_tuning.py
uv run python scripts/run_evaluation.py

# 5. Run perturbation-based explanation validation & advanced experiment suite
uv run python scripts/run_explanation_validation.py
uv run python scripts/run_adversarial_and_residual_analysis.py
uv run python scripts/run_advanced_experiments.py

# 6. Verify code quality, tests, and repository hygiene
uv run ruff check .
uv run ruff format --check .
uv run pytest
uv run python scripts/security_audit.py
```

## 4. Clean-Clone Verification
Before release, reproducibility is verified in an isolated temporary clone (`git clone --branch rap-assignment`) using `uv sync --locked --dev`, fresh data download/validation, `ruff`, `pytest`, and `scripts/security_audit.py` to confirm zero reliance on uncommitted or untracked local state.
