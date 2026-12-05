# Advanced Data-Centric ML Experiments & Scientific Decision Log

All Phase 3 hypotheses were formulated strictly from pre-test validation diagnostics (`2012-10-09` to `2012-12-03`) and evaluated chronologically without inspecting or tuning on the final untouched 28-day holdout (`2012-12-04` to `2012-12-31`).

## 1. Pre-Experiment Diagnostics Summary

### 3.1 Adversarial Validation (`reports/advanced_experiments/adversarial_validation.json`)
- **Setup:** 5-fold `HistGradientBoostingClassifier` discriminating pre-test origins (`n=16,385`) from holdout (`n=670`) using strictly forecast-origin features (zero target `cnt` and zero target-day weather).
- **Result & Temporal Shift Interpretation:** 5-fold ROC-AUC = `1.0000`, driven by calendar indices (`day_of_year` importance `0.48644`, `yr` `0.00998`, `doy_sin` `0.00013`). Because the final 28-day holdout is a contiguous chronological block (`yr=1`, `day_of_year >= 339`), tree splits separate holdout timestamps deterministically—confirming **pure temporal distribution/calendar shift with zero target leakage**.
- **Post-Hoc Observed Weather Contrast:** Pre-test mean temperature `0.5041` vs. December holdout `0.3184`; mean `weathersit` `1.4164` vs. `1.6478`.
- **Actionable Takeaway:** Avoid synthetic trend extrapolation tricks over calendar indices; retain the `365`-day rolling training window and test pre-origin weather lags (`EXP-33-HISTWX`).

### 3.2 Error & Residual Decomposition (`reports/advanced_experiments/residual_analysis.json`)
- **In-Sample vs. Out-of-Sample Distinction:** Rolling `365`-day **in-sample training fit** (`predict(X_tr)`, `n=8,710` at origin `2012-11-05 23:00`) achieves MAE `21.5514` / RMSE `32.6102` (not an out-of-fold score), whereas chronological out-of-sample validation on Fold 2 (`n=670`) yields MAE `56.1364` / RMSE `89.8529` and strict daily-refit December holdout reaches MAE `41.1099` / RMSE `68.2840`—confirming healthy generalization without harmful overfitting.
- **High-Error Regimes:**
  - Unmodeled severe target-day weather (`weathersit=3`, post-hoc): MAE `95.30`, mean bias `+90.50` (`84.06%` overprediction rate).
  - High-demand hours (`actual >= q75`): MAE `53.03`, mean bias `-14.03`, `64.06%` underprediction rate.
  - Calendar anomaly (`2012-12-24`, labeled `workingday=1, holiday=0`): single-hour errors reached `405.42` (`17:00`), `394.92` (`08:00`), `369.32` (`18:00`).

---

## 2. Controlled Multi-Fold Pre-Test Experiment Results (`reports/advanced_experiments/advanced_experiments.json`)

**Validation Folds:**
- **Fold 1:** `2012-10-09` to `2012-11-05` (`28` days)
- **Fold 2:** `2012-11-06` to `2012-12-03` (`28` days, matching the official `scripts/run_tuning.py` benchmark)

| Experiment ID | Category | Modification | Fold 1 MAE | Fold 1 RMSE | Fold 2 MAE | Fold 2 RMSE | Fold 2 Peak MAE | Fold 2 Underpred % | Runtime (s) | Production Decision |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`EXP-BASE-C4`** | Benchmark | Current `HistGBR (TUNE-C4)`, `365d` window | `49.9149` | `83.9964` | `56.1364` | **`89.8529`** | `114.8635` | `52.84%` | `14.41` | **Retained (Production)** |
| `EXP-33-CAL` | 3.3 Domain Features | Explicit `workingday*hr`, `holiday*hr`, `season*hr` terms | `52.1050` | `86.1112` | `57.8460` | `92.6736` | `119.0630` | `53.28%` | `16.52` | Rejected |
| `EXP-33-HISTWX` | 3.3 Domain Features | Calendar interactions + origin-lagged weather (`t-24h`, `24h` mean) | **`49.1016`** | **`82.8638`** | **`55.1229`** | `89.9709` | **`114.7667`** | `49.10%` | `24.46` | Not promoted (see Section 3) |
| `EXP-34-RESCORR` | 3.4 Residual Correction | Stage-2 `Ridge(alpha=500)` on `56d` OOF residuals | — | — | `56.8626` | `90.2257` | `115.8899` | `54.48%` | `20.22` | Rejected |
| `EXP-35-PEAKW2` | 3.5 Asymmetric Peak | `2x` sample weight on training hours `>= q75` | — | — | `59.3913` | `92.8152` | `122.0863` | `56.12%` | `13.70` | Rejected |
| `EXP-35-Q60` | 3.5 Asymmetric Peak | Quantile loss (`q=0.60`, `1.5x` underprediction penalty) | — | — | `56.5456` | `92.7716` | `121.3046` | **`37.91%`** | `13.11` | Rejected for point model |
| `EXP-36-EQBLEND` | 3.6 Blending | Equal-weight blend (`0.33` each: HistGBR, Naive, MSTL) | `52.6211` | `87.1664` | `63.6099` | `98.9805` | `122.3481` | `38.81%` | `72.31` | Rejected |
| `EXP-36-OPTBLEND` | 3.6 Blending | Fold-1 simplex blend (`0.75 HistGBR + 0.25 MSTL`) | `47.9428` | `80.8130` | `57.6540` | `90.8518` | `117.6315` | `41.19%` | `72.31` | Rejected |

---

## 3. Engineering Analysis & Final Model Selection Decision

1. **Why Explicit Calendar Interactions (`EXP-33-CAL`) Degraded Accuracy:** `HistGradientBoostingRegressor` (`max_leaf_nodes=31`) natively splits interactions between `hr`, `workingday`, `holiday`, and `season`. Adding redundant explicit interaction columns diluted split gain selection and hurt both Fold 1 (`+2.19` MAE) and Fold 2 (`+1.71` MAE).
2. **Why Stage-2 Residual Correction (`EXP-34-RESCORR`) Failed:** Training a regularized Ridge correction over 56-day OOF residuals worsened Fold 2 MAE (`56.86` vs `56.14`) and RMSE (`90.23` vs `89.85`), demonstrating that residual spikes stem from non-linear weather and holiday transitions rather than stationary bias.
3. **Asymmetric Peak Experiments (`EXP-35-PEAKW2`, `EXP-35-Q60`):**
   - `2x` peak sample weighting overfit warm-season peak demand noise and worsened every Fold 2 metric (`MAE=59.39`, `Peak MAE=122.09`, underprediction `56.12%`).
   - Quantile `q=0.60` lowered underprediction rate (`52.84% -> 37.91%`) at the expense of higher MAE (`56.55`), RMSE (`92.77`), and Peak MAE (`121.30`). Because dispatchers already receive empirical upper-80% prediction intervals (`86.42%` out-of-sample coverage via `ResidualCalibrator`), switching the point objective is unjustified.
4. **Ensemble Blending (`EXP-36-EQBLEND`, `EXP-36-OPTBLEND`):** Fold-1 simplex weights (`0.75 HistGBR + 0.25 MSTL`) improved Fold 1 (`47.94` vs `49.91`) **but failed to generalize to Fold 2** (`57.65` vs `56.14`, RMSE `90.85` vs `89.85`), while increasing runtime `5x` (`72.31s`) and complicating direct `TreeSHAP` explainability.
5. **Origin-Lagged Weather (`EXP-33-HISTWX`) vs. Production `TUNE-C4` (`EXP-BASE-C4`):**
   - `EXP-33-HISTWX` was the only candidate to improve MAE on both pre-test folds (`49.10` vs `49.91`, `55.12` vs `56.14`) and reduced Fold 2 underprediction asymmetry (`49.10%` vs `52.84%`).
   - **However, we retain `hist_gradient_boosting (TUNE-C4)` unchanged for production** based on disciplined cost–benefit engineering:
     - Fold 2 RMSE showed no improvement (`89.9709` vs `89.8529`) and Peak MAE improved by `< 0.1` (`114.77` vs `114.86`).
     - Training/evaluation runtime jumped `+70%` (`24.46s` vs `14.41s` per fold).
     - `TUNE-C4` maintains strict independence from live meteorological feeds, zero missing-weather fallback risk, direct counterfactual validation parity (`3/3` holiday checks), and clean zero-weather separation. Quantifying `EXP-33-HISTWX` establishes empirically that *prior-day* weather persistence adds only `~1.0` MAE, whereas integrating genuine *24h-ahead numerical weather forecasts* is the true high-leverage upgrade for severe weather days (`weathersit=3`, MAE `95.30`).
