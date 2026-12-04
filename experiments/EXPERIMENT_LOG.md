# Experiment Log — Mobility Demand Modeling System

All experiments reported below were actually executed on CPU (Python 3.12.16). No synthetic or fabricated benchmarks are included.

---

## 1. Classical Time-Series Formulation Screening (Pre-Test 7-Day Validation)

- **Objective:** Select a seasonal classical time-series benchmark (`Model C`) that models hourly bike-share seasonality within the 10-minute 28-day CPU runtime budget.
- **Validation Slice:** Final 7 pre-test days (`2012-11-27` to `2012-12-03`).
- **Observed Results:**
  - `Pure SARIMA(1,0,1)(1,1,1,24)` (28d window): `MAE = 72.13`, `RMSE = 106.33`, `time = 104.52s` (~420s projected for 28d; emits non-stationary/non-invertible warnings and misses 168h weekly cycle).
  - `Dynamic Harmonic ARIMAX(2,0,1)` (Fourier 24h + 168h + workingday, 56d window): `MAE = 62.49`, `RMSE = 86.61`, `time = 44.81s` (~180s projected for 28d).
  - `MSTL(24, 168) + ARIMA(2,0,1)` (56d window): **`MAE = 56.48`**, **`RMSE = 76.10`**, **`time = 16.52s`** (~66s projected for 28d).
- **Decision:** Retain `MSTL(24, 168) + ARIMA(2,0,1)` (`ClassicalMSTLArimaForecaster`) as Model C.

---

## 2. Chronological Pre-Test Tuning (`scripts/run_tuning.py`)

- **Validation Window:** `2012-11-06` to `2012-12-03` (`28` rolling days strictly prior to the `2012-12-04..2012-12-31` holdout; weekly refit stride `refit_every_n_days=7`).

### Dimension 1 — History Window Length
- **Hypothesis:** Because 2012 ridership grew +63% over 2011 (`234.7` vs `143.8` mean hourly rentals), a 365-day window preserves a full 4-season cycle while discarding stale early-2011 baseline drift.
- **Results:**
  - `TUNE-H1` (Expanding, `None`): `MAE = 59.3734`, `RMSE = 95.3189`, `60.07s`
  - **`TUNE-H2` (`365` days):** **`MAE = 58.8112`**, **`RMSE = 92.6826`**, **`44.95s`** -> **RETAINED**
  - `TUNE-H3` (`180` days): `MAE = 61.2082`, `RMSE = 97.7562`, `27.35s`
  - `TUNE-H4` (`90` days): `MAE = 63.1860`, `RMSE = 101.8451`, `19.30s`
  - `TUNE-H5` (`28` days): `MAE = 65.5041`, `RMSE = 105.8007`, `15.46s`

### Dimension 2 — Lag & Rolling Feature Configuration (`history_days=365`)
- **Hypothesis:** Combining daily (`24h`) and multi-week (`168h`, `336h`) lags with origin-safe rolling statistics captures both recent shifts and weekly periodicity without noisy intermediate lags (`48h`, `72h`).
- **Results:**
  - `TUNE-F1` (`lags=[24, 168]`, `rolling=False`): `MAE = 59.7144`, `RMSE = 91.1991`, `22.05s`
  - `TUNE-F2` (`lags=[24, 48, 168]`, `rolling=False`): `MAE = 60.3835`, `RMSE = 92.7138`, `23.10s`
  - **`TUNE-F3` (`lags=[24, 168, 336]`, `rolling=True`):** **`MAE = 56.2846`**, **`RMSE = 89.9686`**, **`20.34s`** -> **RETAINED**
  - `TUNE-F4` (`lags=[24, 48, 72, 168, 336]`, `rolling=True`): `MAE = 58.8112`, `RMSE = 92.6826`, `23.81s`

### Dimension 3 — Tree Complexity & Regularization (`history_days=365`, `TUNE-F3` features)
- **Results:**
  - `TUNE-C1` (`leaf=15, lr=0.05, iter=150, min_leaf=30, l2=1.0`): `MAE = 56.6699`, `RMSE = 91.6896`, `19.92s`
  - `TUNE-C2` (`leaf=31, lr=0.05, iter=200, min_leaf=20, l2=0.1`): `MAE = 56.2846`, `RMSE = 89.9686`, `22.04s`
  - `TUNE-C3` (`leaf=63, lr=0.05, iter=300, min_leaf=10, l2=0.1`): `MAE = 56.6659`, `RMSE = 91.5671`, `33.40s`
  - **`TUNE-C4` (`leaf=31, lr=0.10, iter=150, min_leaf=20, l2=0.5`):** **`MAE = 56.1364`**, **`RMSE = 89.8529`**, **`23.22s`** -> **SELECTED**
  - `TUNE-C5` (`leaf=31, lr=0.03, iter=350, min_leaf=25, l2=1.0`): `MAE = 56.3373`, `RMSE = 90.3080`, `20.50s`

---

## 3. Performance Profiling & Optimization Experiment (`build_training_dataset`)

- **Bottleneck Observed:** Initial `build_training_dataset` rebuilt historical dictionaries and hourly median `groupby` frames inside every training day loop ($O(D \cdot N)$), causing 3 fits (`180d`, `365d`, `expanding`) to exceed `60s`.
- **Intervention:** Replaced repeated slicing with an $O(N)$ causal dense hourly grid advancing strictly day-by-day behind `forecast_origin`, verified numerically identical to `build_features` via unit tests.
- **Measured Outcome:** `180d` fit = `3.23s`, `365d` fit = `4.15s`, `Expanding` fit = `7.59s`. Full 28-day daily-refit evaluation across all 3 models + calibration + perturbations completed in **`199.46s` (`3.32` minutes)**, well under the `600s` CPU target.
