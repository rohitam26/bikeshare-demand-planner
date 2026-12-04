# Master Implementation & RAP Compliance Checklist

Status legend:
- `VERIFIED`: Implemented and confirmed via automated test, script execution, or direct inspection.
- `IMPLEMENTED`: Implemented cleanly; awaiting external action or user artifact.
- `BLOCKED`: Blocked by external dependency/access issue.
- `NOT COMPLETE`: Outstanding user deliverable (e.g., demo video recording).

---

## 1. Environment, Git & Security
| Item | Status | Evidence / Command / File |
|---|---|---|
| Python 3.12 & `uv` lockfile | `VERIFIED` | `.python-version` (`3.12.16`), `pyproject.toml`, `uv.lock` (`uv sync --dev`) |
| Git initialized (`main` + `rap-assignment`) | `VERIFIED` | `git branch -a`, commits `0258458`..`7797493`+ |
| `.gitignore`, `.env.example`, `LICENSE` | `VERIFIED` | `.gitignore`, `.env.example`, `LICENSE` (MIT) |
| Automated secret & hygiene scan | `VERIFIED` | `uv run python scripts/security_audit.py` + `git diff --check` |
| GitHub Actions CI with least-privilege permissions | `VERIFIED` | `.github/workflows/ci.yml` (`permissions: contents: read`) |
| Remote GitHub push (`rohitam26/applied-ml-engineering`) | `BLOCKED` | `git ls-remote origin` returns `Repository not found` (needs user repo creation) |

## 2. Data Engineering & Leakage Prevention
| Item | Status | Evidence / Command / File |
|---|---|---|
| UCI Bike Sharing acquisition (`hour.csv` immutable) | `VERIFIED` | `scripts/download_data.py` (`17,379` rows, SHA-256 verified) |
| Schema, nulls, duplicates, timestamp gaps validated | `VERIFIED` | `scripts/validate_data.py` -> `reports/data_validation.json` (`165` gaps noted, `0` fabricated) |
| Exploratory data analysis & plots | `VERIFIED` | `scripts/run_eda.py` -> `reports/eda_summary.json`, 4 PNGs in `reports/figures/` |
| Untouched 28-day final holdout (`2012-12-04..2012-12-31`) | `VERIFIED` | `split_final_test_days` + `tests/unit/test_features.py` |
| Single forecast origin `(D-1) 23:00` & no target weather | `VERIFIED` | `features/contract.py`, `features/builder.py` (`670` observed test hours) |
| Adversarial leakage & target-mutation tests | `VERIFIED` | `tests/leakage/test_leakage_prevention.py` (passed) |

## 3. Models, Tuning & 28-Day Evaluation
| Item | Status | Evidence / Command / File |
|---|---|---|
| Model A: Seasonal Naive (`t - 168h`) | `VERIFIED` | `models/baseline.py` -> Test MAE `62.88`, RMSE `110.18` |
| Model B: `HistGradientBoostingRegressor` | `VERIFIED` | `models/gradient_boosting.py` -> Test MAE `41.11`, RMSE `68.28` (Selected) |
| Model C: Classical (`MSTL(24,168) + ARIMA(2,0,1)`) | `VERIFIED` | `models/classical_forecaster.py` -> Test MAE `67.39`, RMSE `101.36` |
| Chronological pre-test tuning (`>=3` dimensions) | `VERIFIED` | `scripts/run_tuning.py` -> 14 runs (`TUNE-C4` val MAE `56.14`) |
| Rolling 28-day evaluation under 10-min CPU budget | `VERIFIED` | `scripts/run_evaluation.py` -> fresh `199.46s` (`3.32 min < 600s`) |

## 4. Explainability, Validation, Uncertainty & UI
| Item | Status | Evidence / Command / File |
|---|---|---|
| Model-faithful daily & top-3 peak explanations | `VERIFIED` | `explainability/` (TreeSHAP `< 1e-2` reconciliation, Baseline lookup, Classical decomposition) |
| Plain-language text free of raw identifiers | `VERIFIED` | `assert_no_technical_jargon` in `tests/explainability/` |
| Perturbation-based explanation validation | `VERIFIED` | `scripts/run_explanation_validation.py` -> `14 PASS, 8 FAIL, 1 INCONCLUSIVE, 4 INVALID_TEST` (`63.6%` valid conclusive pass rate) |
| Pre-test residual calibration & empirical test coverage | `VERIFIED` | `uncertainty/calibrator.py` (`78.51%` pre-test, `86.42%` out-of-sample test coverage) |
| Forecast-time holiday/unusual-day warnings | `VERIFIED` | `2012-12-25` Christmas Day flagged `High Uncertainty` |
| Aggregate operational recommendations (no station claims) | `VERIFIED` | `recommendations/operator_advisor.py` |
| Interactive 3-view Streamlit dashboard | `VERIFIED` | `app/Home.py`, `01_Model_Laboratory.py`, `02_Explanation_and_Trust.py` (`AppTest` passed) |

## 5. Submission Deliverables
| Item | Status | Evidence / Command / File |
|---|---|---|
| Comprehensive `README.md` & `docs/` suite | `VERIFIED` | `README.md`, `docs/explanation_method_writeup.md`, `docs/data_and_leakage.md`, `docs/model_selection.md`, `docs/limitations.md` |
| Demo script (`docs/demo_script.md`) | `VERIFIED` | `docs/demo_script.md` (with 4:20 structure & verbatim leakage statement) |
| Live application screenshots | `VERIFIED` | `reports/screenshots/01_forecast_explorer.png`, `02_model_laboratory.png`, `03_explanation_and_trust.png` (captured & visually verified) |
| 3–5 minute recorded demo video + link in `README.md` | `NOT COMPLETE` | Requires user recording of the running Streamlit app |
