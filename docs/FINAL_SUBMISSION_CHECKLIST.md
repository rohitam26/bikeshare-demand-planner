# Final Submission Checklist

## Data & Forecasting
- [x] Official UCI Bike Sharing dataset acquired immutably into `data/raw/` (`17,379` rows)
- [x] Schema, duplicates, chronological ordering, and `165` missing hourly timestamps validated (`reports/data_validation.json`)
- [x] Final 28 calendar days (`2012-12-04` to `2012-12-31`, `670` observed rows) reserved as untouched holdout
- [x] Single forecast origin `(D-1) 23:00:00` enforced across all 24 hourly predictions
- [x] Observed target-day weather excluded from primary operational features
- [x] Three distinct approaches implemented and compared: `SeasonalNaiveBaseline`, `HistGBRForecaster`, `ClassicalMSTLArimaForecaster`
- [x] Three hyperparameter dimensions tuned strictly on pre-test validation (`TUNE-H1..H5`, `TUNE-F1..F4`, `TUNE-C1..C5`)
- [x] Rolling 28-day evaluation completed on CPU in `318.73s` (`< 600s` budget)

## Explainability, Uncertainty & Application
- [x] Model-faithful explanations (`TreeSHAP` for `HistGBR`, `t-168h` lookup for Baseline, `MSTL+ARIMA` decomposition for Classical)
- [x] Daily + top-3 peak-hour explanations with plain language and zero raw variable names
- [x] Pre-test residual calibration (`78.51%` empirical 80% coverage) + forecast-time holiday warnings
- [x] Perturbation-based explanation validation persisted (`reports/explanation_validation.json`)
- [x] Aggregate operational recommendations with explicit station-level scope disclaimer
- [x] Interactive 4-view Streamlit dashboard verified via `AppTest`

## Engineering, QA & Remaining User Actions
- [x] Python 3.12 (`uv`) + `pyproject.toml` + `uv.lock`
- [x] `ruff check .`, `ruff format --check .`, and `pytest` (`28 passed`)
- [x] GitHub Actions CI configured (`.github/workflows/ci.yml`)
- [x] Clean incremental milestone commits on `rap-assignment` preserving `main`
- [ ] **User action required:** Create/enable GitHub repository `rohitam26/applied-ml-engineering` (currently returns `Repository not found` on `git ls-remote origin`), then push `main` and `rap-assignment`
- [ ] **User action required:** Place `Bike Share Demand Planner.docx` in `docs/assignment/` if archiving the original DOCX locally
- [ ] **User action required:** Record the 3–5 minute demo video using `docs/demo_script.md` and insert the video link into `README.md`
