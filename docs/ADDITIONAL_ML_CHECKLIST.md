# Additional ML Engineering Readiness Checklist

This checklist tracks the Phase 4 production ML readiness, data-centric experimentation, and governance checks independently from the original 138-point submission checklist (`docs/implementation_checklist.md`).

| ID | Category | Readiness Check | Status | Verification Evidence |
|---|---|---|---|---|
| `AML-01` | Data Quality | Full missingness, duplicates, schema, and chronological monotonicity check | `VERIFIED` | `scripts/validate_data.py` -> `reports/data_validation.json` (`17,379` rows, `0` nulls/dups) |
| `AML-02` | Data Quality | Target distribution quantiles, anomaly audit, and real-world event verification | `VERIFIED` | `reports/advanced_experiments/data_quality_outliers.json` (`2012-10-29` Sandy `cnt=22`, peaks `943..977`) |
| `AML-03` | Data Quality | Documentation of historical hourly gaps (`165` slots) without synthetic fabrication | `VERIFIED` | `docs/DATA_QUALITY_AUDIT.md`, `reports/data_validation.json` |
| `AML-04` | Data Quality | Target-time & forecast-origin leakage contract with automated adversarial tests | `VERIFIED` | `src/mobility_demand/features/contract.py`, `tests/leakage/test_leakage_prevention.py` |
| `AML-05` | Regime & Drift | Adversarial validation quantifying temporal shift (`ROC-AUC = 1.0`, zero target leakage) | `VERIFIED` | `reports/advanced_experiments/adversarial_validation.json` (`day_of_year = 0.48644`, strictly forecast-origin features) |
| `AML-06` | Overfitting | In-sample training fit (`21.33` MAE) vs. chronological out-of-sample (`53.84` val, `39.92` test) verified | `VERIFIED` | `reports/advanced_experiments/residual_analysis.json`, `docs/OVERFITTING_AND_RESIDUAL_ANALYSIS.md` |
| `AML-07` | Overfitting | Segmented residual analysis by hour, horizon, calendar, weather, and demand regime | `VERIFIED` | `reports/advanced_experiments/residual_analysis.json` (`weathersit=3` MAE `86.37`, `2012-12-24` anomalies) |
| `AML-08` | Experimentation | Controlled multi-fold ablation of calendar interaction & origin-weather lag features | `VERIFIED` | `reports/advanced_experiments/advanced_experiments.json` (`EXP-33-CAL`, `EXP-33-HISTWX`) |
| `AML-09` | Experimentation | Out-of-fold Stage-2 Ridge residual correction tested cleanly prior to holdout | `VERIFIED` | `EXP-34-RESCORR` (`56.86 / 90.23` vs benchmark `56.14 / 89.85`, rejected) |
| `AML-10` | Experimentation | Asymmetric peak weighting (`2x`) & quantile loss (`q=0.60`) trade-off quantified | `VERIFIED` | `EXP-35-PEAKW2` (`59.39`), `EXP-35-Q60` (`37.91%` underpred, `121.30` Peak MAE, rejected) |
| `AML-11` | Experimentation | Diverse model blending (`Equal` & `Fold-1 Simplex`) evaluated out-of-fold on Fold 2 | `VERIFIED` | `EXP-36-EQBLEND` (`63.61`), `EXP-36-OPTBLEND` (`47.94 F1 -> 57.65 F2`, rejected) |
| `AML-12` | Explainability | Model-faithful TreeSHAP, baseline lookup, and MSTL decomposition switch dynamically | `VERIFIED` | `src/mobility_demand/explainability/`, `tests/explainability/`, Streamlit screenshots |
| `AML-13` | Explainability | History-consistent counterfactual perturbation checks (`16/21` valid conclusive, `3/3` holiday, `86.7%` 28d concept sign match) | `VERIFIED` | `reports/explanation_validation.json`, `docs/EXPLANATION_VALIDATION.md` |
| `AML-14` | Uncertainty | Empirical 80% prediction interval coverage verified out-of-sample per model (`89.85%` HistGBR holdout) | `VERIFIED` | `reports/evaluation_summary.json`, `src/mobility_demand/uncertainty/calibrator.py` |
| `AML-15` | Reproducibility | Locked Python `3.12` + `uv.lock` environment, pinned seeds, and relative paths | `VERIFIED` | `pyproject.toml`, `uv.lock`, `src/mobility_demand/config.py`, `docs/REPRODUCIBILITY.md` |
| `AML-16` | Monitoring | Production drift thresholds (PSI, missingness, MAE, coverage, fallback) specified | `VERIFIED` | `docs/DRIFT_MONITORING.md` |
| `AML-17` | Operations | End-to-end CPU budget verified well under `600s` (`234.97s` full pipeline; `93.91s` HistGBR 28d backtest) | `VERIFIED` | `reports/model_comparison.csv`, `docs/OPERATIONAL_READINESS.md` |
| `AML-18` | Fairness & Privacy | Zero PII/demographics audit & network-level equity boundaries documented | `VERIFIED` | `docs/OPERATIONAL_READINESS.md`, `data/raw/hour.csv` schema inspection |
| `AML-19` | Security | Secret hygiene audit across all tracked files/commits & least-privilege CI | `VERIFIED` | `scripts/security_audit.py`, `docs/security_checklist.md`, `.github/workflows/ci.yml` |
| `AML-20` | Publishing | Remote repository SHA-256 vs local SHA-1 push blocker diagnosed without history loss | `BLOCKED` | `GIT_TRACE_PACKET=1 git ls-remote origin` (`object-format=sha256` on GitHub remote) |

## Summary Status Counts

| Status | Count |
|---|---:|
| `VERIFIED` | 19 |
| `BLOCKED` | 1 |
| **Total** | **20** |
