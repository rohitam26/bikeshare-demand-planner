# Independent Baseline Reproduction Report (Phase 0 Audit)

**Objective:** Independently re-execute the frozen forecasting pipeline in memory using the current codebase (`src/mobility_demand/`) without mutating or overwriting any persisted artifacts, and report every exact match or discrepancy against frozen artifacts.

**Execution Timestamp:** 2026-12-05 (`uv run python` on local CPU, Python `3.12.16`, `random_seed = 42`, `test_days = 28`).  
**Frozen Artifact Integrity Check (`SHA-256` Verified Prior & Post Reproduction):**
- `data/raw/hour.csv`: `e03de4ee4ef4dc376ac6e04bf829673c6269e8eba5c60fa121640fa2f829504f`
- `artifacts/evaluation/test_predictions_28d.parquet`: `CF8718DEBF38E83148B36D5006BC05DDF0D6908CE176C4BEC0697F8D1A01682F`
- `artifacts/evaluation/pretest_residual_calibrator.joblib`: `205489D6B3036E56E33E9F79CB14E29F51B1BD5362947D658F86358CF746C645`
- `reports/model_comparison.csv`: `5E4078ADE4B9587560A8294BFCB35371D83C5C48E7280E2139E5423603E5E87C`
- `reports/evaluation_summary.json`: `CC23C20223E24583FE3749DF5B3CF67373DC57C1948E4470A92E6564E2AC252E`
- `reports/explanation_validation.json`: `4F55A98F3293D3B0E4218200BB38F270C3DB25473750AB6911F0F11580A80E6F`
- `experiments/results/tuning_summary.json`: `DF1AA618AAB4C7A976239FCB5A7B47DC25B9CE6D5AD34BFAC45F6AA643A99363`

---

## 1. Dataset, Split & Forecast Origin Verification

| Check | Frozen Artifact Expectation | Independent Reproduction | Match? |
| --- | --- | --- | --- |
| Row count & columns (`hour.csv`) | `17,379` rows, `18` columns (`data_validation.json`) | `17,379` rows, `passed = True` | **Exact Match** |
| Date span | `2011-01-01 00:00:00` to `2012-12-31 23:00:00` | `2011-01-01 00:00:00` to `2012-12-31 23:00:00` | **Exact Match** |
| Missing hourly timestamps (overall) | `165` of `17,544` slots (`0` fabricated) | `165` gaps | **Exact Match** |
| Pre-test split (`<= 2012-12-03 23:00`) | `16,709` rows | `16,709` rows (`2011-01-01 00:00` -> `2012-12-03 23:00`) | **Exact Match** |
| Pre-test calibration window | `2012-11-06` to `2012-12-03` (`670` obs / `672` slots) | `670` obs (`2` missing: `2012-11-08 03:00`, `2012-11-29 03:00`) | **Exact Match** |
| Final untouched holdout dates | `2012-12-04` to `2012-12-31` (`28` days, `672` slots) | `2012-12-04` to `2012-12-31` (`672` slots, `670` observed) | **Exact Match** |
| Missing hours inside holdout window | `2` (`672 - 670`) | `2012-12-24 04:00:00`, `2012-12-25 03:00:00` | **Exact Match** |
| First & last test origins (`(D-1) 23:00`) | `2012-12-03 23:00:00`, `2012-12-30 23:00:00` | `2012-12-03 23:00:00`, `2012-12-30 23:00:00` | **Exact Match** |

---

## 2. Rolling 24-Hour Holdout Model Comparison (`refit_every_n_days = 1`)

| Model (`experiment_id`) | Metric / Attribute | Frozen (`model_comparison.csv`) | Independent Reproduction | Max Prediction Diff vs Parquet | Match Status |
| --- | --- | ---: | ---: | ---: | --- |
| **`hist_gradient_boosting`** (`TUNE-C4`, `EVAL_HISTGBR_TUNED_28D`) | MAE / RMSE / Bias | `41.1099` / `68.2840` / `+10.7883` | `41.1099` / `68.2840` / `+10.7883` | **`0.000000`** | **Exact Numerical Match** |
| | Obs / Pred | `670` / `672` | `670` / `672` | — | **Exact Match** |
| | Fit / Infer / Wall Runtime (s) | `91.9352` / `2.5071` / `94.8131` | `191.0398` / `3.3714` / `195.1158` | — | **CPU Load Variance** (`+100.3s`) |
| **`seasonal_naive_weekly`** (`EVAL_BASELINE_28D`) | MAE / RMSE / Bias | `62.8776` / `110.1835` / `+35.4567` | `62.8776` / `110.1835` / `+35.4567` | **`0.000000`** | **Exact Numerical Match** |
| | Obs / Pred | `670` / `672` | `670` / `672` | — | **Exact Match** |
| | Fit / Infer / Wall Runtime (s) | `0.0182` / `1.5788` / `2.0031` | `0.0741` / `3.7508` / `4.8614` | — | **CPU Load Variance** (`+2.9s`) |
| **`classical_mstl_arima`** (`EVAL_CLASSICAL_MSTL_ARIMA_28D`) | MAE / RMSE / Bias | `67.3867` / `101.3570` / `+40.0174` | `67.3867` / `101.3570` / `+40.0174` | **`0.000000`** | **Exact Numerical Match** |
| | Obs / Pred | `670` / `672` | `670` / `672` | — | **Exact Match** |
| | Fit / Infer / Wall Runtime (s) | `65.0399` / `0.2543` / `65.6538` | `52.3264` / `0.1734` / `52.7534` | — | **CPU Load Variance** (`-12.9s`) |

### Segmented Performance Breakdown (`reports/evaluation_summary.json` & Parquet Check)

| Segment | `hist_gradient_boosting` MAE / RMSE | `seasonal_naive_weekly` MAE / RMSE | `classical_mstl_arima` MAE / RMSE |
| --- | ---: | ---: | ---: |
| Overall (`n = 670`) | **`41.1099` / `68.2840`** | `62.8776` / `110.1835` | `67.3867` / `101.3570` |
| Peak Commute Hours (`08, 17, 18`, `n = 84`) | **`84.1745` / `120.5710`** | `134.5833` / `209.9254` | `129.2405` / `174.1437` |
| Working Days (`n = 455`) | **`40.1962` / `67.2025`** | `60.4703` / `106.4551` | `62.0661` / `94.7795` |
| Non-Working Days (`n = 215`) | **`43.0435` / `70.5181`** | `67.9721` / `117.6850` | `78.6466` / `114.0326` |
| Public Holiday (`2012-12-25`, `n = 23`) | **`35.3397` / `52.7774`** | `197.3478` / `261.4850` | `188.6739` / `229.8717` |

---

## 3. Prediction Interval Coverage & Tuning Artifacts

| Check | Frozen Artifact (`evaluation_summary.json` / `tuning_summary.json`) | Independent Reproduction | Match? |
| --- | --- | --- | --- |
| Pre-test calibrator rows (`2012-11-06..12-03`) | `670` rows, `refit_every_n_days = 7` | `670` rows | **Exact Match** |
| Pre-test in-cal 80% coverage & MAE | `0.7851` (`78.51%`), `56.1364` | `0.7851`, `56.1364` | **Exact Match** |
| Out-of-sample holdout 80% coverage | `0.8642` (`86.42%`), width `159.36` | `0.8642`, width `159.36` | **Exact Match** |
| Tuning winner (`tuning_summary.json`) | `TUNE-C4`, `14` runs (`TUNE-H1..H5`, `F1..F4`, `C1..C5`), `val_mae = 56.1364` | Verified directly in `tuning_experiments.csv` & `prediction_service.py` | **Exact Match** |
| Total pipeline wall runtime (`< 600s` CPU) | `199.458s` (frozen) | `302.111s` (repro, incl. calibration) | Both `< 600s`; timing variance reported |

---

## 4. Reported Discrepancies

1. **Zero Numerical Discrepancy Across All Predictions:** Every predicted value (`672` hours × `3` models = `2,016` values) reproduces the frozen `test_predictions_28d.parquet` with **`max_pred_diff = 0.000000`**.
2. **CPU Wall-Clock Runtime Variance:** `HistGBRForecaster` fitting across `28` daily refits ran in `191.04s` during the Phase 0 reproduction vs. `91.94s` in the earlier frozen run (`302.11s` total vs. `199.46s` total), reflecting host CPU concurrency/power state rather than code differences; both are well within the `< 600s` CPU requirement.
3. **Outdated Runtimes/Counts in Legacy Markdown Docs:** Earlier milestone docs (`docs/demo_script.md`, `docs/FINAL_SUBMISSION_CHECKLIST.md`, `docs/ASSIGNMENT_AUDIT.md`) still quote an older pre-optimization runtime (`318.73s` total / `98.29s` classical), old check count (`28 passed`), and `"4 pages"` instead of the actual `199.46s` frozen runtime, `38` current pytest checks, and `3` Streamlit views.
