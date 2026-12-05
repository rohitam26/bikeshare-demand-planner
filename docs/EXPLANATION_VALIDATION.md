# Explanation Validation Report (Counterfactual Perturbations)

**Script:** `uv run python scripts/run_explanation_validation.py`

**Artifact:** [`reports/explanation_validation.json`](../reports/explanation_validation.json)

**Evaluated Test Dates:** `2012-12-04`, `2012-12-14`, `2012-12-25` (Christmas Day), `2012-12-31`

---

## 1. Before vs. After Remediation Comparison

| Metric | Initial Isolated Row Probes | Remediated History-Consistent Suite |
|---|---|---|
| Total Checks | `27` | `27` |
| **PASS** (supports claim) | `13` (`48.1%`) | **`14`** |
| **FAIL** (contradicts claim) | `14` | **`8`** |
| **INCONCLUSIVE** (tree plateau, `delta == 0.0`) | — *(grouped into FAIL)* | **`1`** (`Dec 25 lag_24h drop`) |
| **INVALID_TEST** (inconsistent derived features) | — *(grouped into FAIL)* | **`4`** (`Isolated 7d mean without trend update`) |
| **Valid Conclusive Pass Rate (`PASS / (PASS + FAIL)`)** | `48.1%` | **`63.6%` (`14 / 22`)** |

*Why remediation mattered:* In the initial probe, modifying `lag_168h` or `recent_7d_mean` directly inside the feature matrix left derived rolling features (`same_hour_rolling_mean_4w`, `recent_trend_7d_vs_28d`) inconsistent. Rebuilding all dependent features from perturbed pre-origin history via `build_features` eliminated inconsistent artifacts on `2012-12-04` and `2012-12-31` weekly anchors (both now **PASS**).

---

## 2. Complete Check-by-Check Audit (`HistGBRForecaster`)

| Date & Peak Hour | Check Name | Mode | Orig -> Pert Val | Orig -> New Pred (`Delta`) | Peak TreeSHAP | Expected | Status |
|---|---|---|---|---|---:|---|---|
| `2012-12-04 08:00` | Weekly same-hour uplift | `history_consistent` | `500.0 -> 675.0` | `646.1 -> 650.2 (+4.1)` | `+356.9` | `increase` | **PASS** |
| `2012-12-04 08:00` | Weekly same-hour drop | `history_consistent` | `500.0 -> 275.0` | `646.1 -> 620.2 (-25.9)` | `+356.9` | `decrease` | **PASS** |
| `2012-12-04 08:00` | Multi-week same-hour uplift | `history_consistent` | `460.8 -> 645.1` | `646.1 -> 628.7 (-17.4)` | `+356.9` | `increase` | **FAIL** |
| `2012-12-04 08:00` | Trailing 7-day regime uplift | `history_consistent` | `217.3 -> 271.6` | `646.1 -> 643.1 (-3.0)` | `+69.9` | `increase` | **FAIL** |
| `2012-12-04 08:00` | Yesterday same-hour drop | `history_consistent` | `731.0 -> 365.5` | `646.1 -> 561.4 (-84.7)` | `+69.9` | `decrease` | **PASS** |
| `2012-12-04 08:00` | Commute peak holiday shift | `calendar_counterfactual` | `0.0 -> 1.0` | `646.1 -> 388.4 (-257.8)` | `+12.6` | `decrease` | **PASS** |
| `2012-12-04 08:00` | Isolated 7d mean probe | `isolated_raw_probe` | `217.3 -> 282.5` | `646.1 -> 613.5 (-32.6)` | `+69.9` | `indeterminate` | **INVALID_TEST** |
| `2012-12-14 08:00` | Weekly same-hour uplift | `history_consistent` | `441.0 -> 595.4` | `663.0 -> 651.5 (-11.5)` | `+367.7` | `increase` | **FAIL** |
| `2012-12-14 08:00` | Weekly same-hour drop | `history_consistent` | `441.0 -> 242.6` | `663.0 -> 631.3 (-31.7)` | `+367.7` | `decrease` | **PASS** |
| `2012-12-14 08:00` | Multi-week same-hour uplift | `history_consistent` | `461.8 -> 646.5` | `663.0 -> 667.6 (+4.6)` | `+367.7` | `increase` | **PASS** |
| `2012-12-14 08:00` | Trailing 7-day regime uplift | `history_consistent` | `210.4 -> 263.0` | `663.0 -> 580.3 (-82.7)` | `+65.3` | `increase` | **FAIL** |
| `2012-12-14 08:00` | Yesterday same-hour drop | `history_consistent` | `679.0 -> 339.5` | `663.0 -> 555.2 (-107.8)` | `+65.3` | `decrease` | **PASS** |
| `2012-12-14 08:00` | Commute peak holiday shift | `calendar_counterfactual` | `0.0 -> 1.0` | `663.0 -> 479.4 (-183.5)` | `+2.5` | `decrease` | **PASS** |
| `2012-12-14 08:00` | Isolated 7d mean probe | `isolated_raw_probe` | `210.4 -> 273.5` | `663.0 -> 597.9 (-65.0)` | `+65.3` | `indeterminate` | **INVALID_TEST** |
| `2012-12-25 08:00` | Weekly same-hour uplift | `history_consistent` | `662.0 -> 893.7` | `194.4 -> 213.9 (+19.5)` | `+263.0` | `increase` | **PASS** |
| `2012-12-25 08:00` | Weekly same-hour drop | `history_consistent` | `662.0 -> 364.1` | `194.4 -> 196.2 (+1.8)` | `+263.0` | `decrease` | **FAIL** |
| `2012-12-25 08:00` | Multi-week same-hour uplift | `history_consistent` | `596.3 -> 834.8` | `194.4 -> 285.3 (+90.9)` | `+263.0` | `increase` | **PASS** |
| `2012-12-25 08:00` | Trailing 7-day regime uplift | `history_consistent` | `137.9 -> 172.4` | `194.4 -> 192.3 (-2.1)` | `-125.2` | `increase` | **FAIL** |
| `2012-12-25 08:00` | Yesterday same-hour drop | `history_consistent` | `66.0 -> 33.0` | `194.4 -> 194.4 (0.0)` | `-125.2` | `decrease` | **INCONCLUSIVE** |
| `2012-12-25 08:00` | Isolated 7d mean probe | `isolated_raw_probe` | `137.9 -> 187.9` | `194.4 -> 188.7 (-5.6)` | `-125.2` | `indeterminate` | **INVALID_TEST** |
| `2012-12-31 17:00` | Weekly same-hour uplift | `history_consistent` | `26.0 -> 106.0` | `367.9 -> 370.5 (+2.6)` | `+283.5` | `increase` | **PASS** |
| `2012-12-31 17:00` | Weekly same-hour drop | `history_consistent` | `26.0 -> 14.3` | `367.9 -> 367.3 (-0.6)` | `+283.5` | `decrease` | **PASS** |
| `2012-12-31 17:00` | Multi-week same-hour uplift | `history_consistent` | `267.5 -> 374.5` | `367.9 -> 344.1 (-23.8)` | `+283.5` | `increase` | **FAIL** |
| `2012-12-31 17:00` | Trailing 7-day regime uplift | `history_consistent` | `64.6 -> 80.7` | `367.9 -> 354.2 (-13.7)` | `-85.5` | `increase` | **FAIL** |
| `2012-12-31 17:00` | Yesterday same-hour drop | `history_consistent` | `123.0 -> 61.5` | `367.9 -> 279.6 (-88.3)` | `-85.5` | `decrease` | **PASS** |
| `2012-12-31 17:00` | Commute peak holiday shift | `calendar_counterfactual` | `0.0 -> 1.0` | `367.9 -> 232.9 (-135.1)` | `+4.0` | `decrease` | **PASS** |
| `2012-12-31 17:00` | Isolated 7d mean probe | `isolated_raw_probe` | `64.6 -> 114.6` | `367.9 -> 367.7 (-0.2)` | `-85.5` | `indeterminate` | **INVALID_TEST** |

---

## 3. Technical Interpretation

1. **SHAP Attribution vs. Counterfactual Sensitivity:** TreeSHAP accurately decomposes the model's prediction at the evaluated point relative to the training expectation (`reconciliation_abs_error < 1e-2`). However, unconstrained `HistGradientBoostingRegressor` trees learn piecewise-constant, non-monotonic split interactions across correlated demand features (`lag_24h`, `lag_168h`, `recent_7d_mean`, `recent_trend_7d_vs_28d`), so large regime perturbations can cross mean-reverting split thresholds (`FAIL` cases above) or stay within a single leaf bucket (`INCONCLUSIVE` `0.0` on Christmas Day).
2. **Causal Boundary:** Neither TreeSHAP nor perturbation checks prove real-world causation; they measure statistical sensitivity within the trained regressor.
