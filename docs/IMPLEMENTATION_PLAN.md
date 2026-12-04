# Implementation Plan

This roadmap organizes the build into verifiable milestones matching the Git commit workflow:

1. **Milestone 1 — Project Foundation (`main`):**
   - Python 3.12 (`uv`) environment, `pyproject.toml`, `uv.lock`, `.gitignore`, `.env.example`, GitHub Actions CI, and assignment audit/architecture documentation.
2. **Milestone 2 — Data Engineering (`rap-assignment`):**
   - Reproducible UCI Bike Sharing dataset download into `data/raw/`, schema/continuity/outlier validation (`scripts/validate_data.py`), and EDA scripts + figures (`reports/figures/`).
3. **Milestone 3 — Leakage-Safe Feature Contract:**
   - Formal `build_features(history, target_timestamps, forecast_origin)` contract excluding target-day weather and same-day actuals, plus adversarial leakage tests.
4. **Milestone 4 — Model Implementations:**
   - Model A: Same-hour-last-week seasonal naive baseline (`t - 168h`) with documented fallback.
   - Model B: `HistGradientBoostingRegressor` with engineered calendar, lag, and rolling demand features.
   - Model C: Classical time-series benchmark (`SARIMA` / justified seasonal classical model within CPU budget).
5. **Milestone 5 — Chronological Tuning & Rolling 28-Day Backtest:**
   - Pre-test chronological tuning across >=3 dimensions (history window, lag set, tree complexity).
   - Untouched 28-day rolling 24h evaluation measuring MAE, RMSE, segmented errors, and wall-clock CPU runtime (<10 min).
6. **Milestone 6 — Explainability, Perturbation Validation & Uncertainty:**
   - Model-faithful TreeSHAP grouped attributions + rule-faithful baseline explanations.
   - Perturbation validation checks (`reports/explanation_validation.json`).
   - Pre-test residual calibration, holiday/rare-calendar reliability signals, and aggregate operator recommendations.
7. **Milestone 7 — Streamlit Dashboard & Final Submission:**
   - Interactive operator dashboard (`Forecast Explorer`, `Model Comparison`, `Explanation Validation`, `Methodology & Reliability`).
   - Full `pytest` + `ruff` verification, complete `README.md`, ~1-page `docs/explanation_method_writeup.md`, demo script, screenshots, and final checklist.
