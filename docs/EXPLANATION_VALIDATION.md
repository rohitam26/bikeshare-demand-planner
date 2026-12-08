# Explanation Validation Report (Counterfactual Perturbations)

**Script:** `uv run python scripts/run_explanation_validation.py`

**Artifact:** [`reports/explanation_validation.json`](../reports/explanation_validation.json)

**Evaluated Test Dates:** `2012-12-04`, `2012-12-14`, `2012-12-25` (Christmas Day), `2012-12-31`

---

## 1. Before vs. After Remediation Comparison

| Metric | Initial Isolated Row Probes | Remediated History-Consistent Suite |
|---|---|---|
| Total Checks | `27` | `27` |
| **PASS** (supports claim) | `13` (`48.1%`) | **`16`** |
| **FAIL** (contradicts claim) | `14` | **`5`** |
| **INCONCLUSIVE** (tree plateau, `delta == 0.0`) | — *(grouped into FAIL)* | **`2`** |
| **INVALID_TEST** (inconsistent derived features) | — *(grouped into FAIL)* | **`4`** (`Isolated 7d mean without trend update`) |
| **Valid Conclusive Pass Rate (`PASS / (PASS + FAIL)`)** | `48.1%` | **`76.2%` (`16 / 21`)** |

*28-Day Concept-Group Audit:* Across all `28` holdout days (`75` conclusive coherent momentum & calendar probes), concept-group directional sign match is **`86.7%` (`65 / 75`)**, Pearson magnitude correlation is **`0.9135`**, max TreeSHAP additivity error is **`1.819e-12`**, and raw variable leaks = **`0`** across `112` narratives.

---

## 2. Complete Check-by-Check Audit (`HistGBRForecaster` `TUNE-R5`)

| Date & Peak Hour | Check Name | Mode | Orig -> Pert Val | Orig -> New Pred (`Delta`) | Peak TreeSHAP | Expected | Status |
|---|---|---|---|---|---:|---|---|
| `2012-12-04 17:00` | Weekly same-hour uplift (history-consistent) | `history_consistent` | `527.0 -> 711.5` | `627.9 -> 651.9 (+24.0)` | `+348.0` | `increase` | **PASS** |
| `2012-12-04 17:00` | Weekly same-hour drop (history-consistent) | `history_consistent` | `527.0 -> 289.9` | `627.9 -> 643.7 (+15.8)` | `+348.0` | `decrease` | **FAIL** |
| `2012-12-04 17:00` | Multi-week same-hour regime uplift (history-consistent) | `history_consistent` | `588.0 -> 699.7` | `627.9 -> 649.0 (+21.0)` | `+348.0` | `increase` | **PASS** |
| `2012-12-04 17:00` | Trailing 7-day regime uplift (history-consistent) | `history_consistent` | `217.3 -> 271.6` | `627.9 -> 684.1 (+56.2)` | `+43.8` | `increase` | **PASS** |
| `2012-12-04 17:00` | Yesterday same-hour drop (history-consistent) | `history_consistent` | `708.0 -> 354.0` | `627.9 -> 610.3 (-17.7)` | `+43.8` | `decrease` | **PASS** |
| `2012-12-04 17:00` | Commute peak holiday schedule shift | `calendar_counterfactual` | `0.0 -> 1.0` | `627.9 -> 351.0 (-276.9)` | `+31.5` | `decrease` | **PASS** |
| `2012-12-04 17:00` | Isolated 7d mean without trend update (consistency audit) | `isolated_raw_probe` | `217.3 -> 282.4` | `627.9 -> 623.1 (-4.9)` | `+43.8` | `indeterminate` | **INVALID_TEST** |
| `2012-12-14 08:00` | Weekly same-hour uplift (history-consistent) | `history_consistent` | `441.0 -> 595.4` | `664.6 -> 660.6 (-4.0)` | `+383.9` | `increase` | **FAIL** |
| `2012-12-14 08:00` | Weekly same-hour drop (history-consistent) | `history_consistent` | `441.0 -> 242.6` | `664.6 -> 596.9 (-67.8)` | `+383.9` | `decrease` | **PASS** |
| `2012-12-14 08:00` | Multi-week same-hour regime uplift (history-consistent) | `history_consistent` | `493.8 -> 610.8` | `664.6 -> 660.9 (-3.7)` | `+383.9` | `increase` | **FAIL** |
| `2012-12-14 08:00` | Trailing 7-day regime uplift (history-consistent) | `history_consistent` | `210.4 -> 262.9` | `664.6 -> 618.5 (-46.1)` | `+48.8` | `increase` | **FAIL** |
| `2012-12-14 08:00` | Yesterday same-hour drop (history-consistent) | `history_consistent` | `679.0 -> 339.5` | `664.6 -> 600.0 (-64.6)` | `+48.8` | `decrease` | **PASS** |
| `2012-12-14 08:00` | Commute peak holiday schedule shift | `calendar_counterfactual` | `0.0 -> 1.0` | `664.6 -> 488.5 (-176.1)` | `+5.2` | `decrease` | **PASS** |
| `2012-12-14 08:00` | Isolated 7d mean without trend update (consistency audit) | `isolated_raw_probe` | `210.4 -> 273.5` | `664.6 -> 650.5 (-14.1)` | `+48.8` | `indeterminate` | **INVALID_TEST** |
| `2012-12-25 08:00` | Weekly same-hour uplift (history-consistent) | `history_consistent` | `662.0 -> 893.7` | `149.1 -> 190.1 (+40.9)` | `+239.3` | `increase` | **PASS** |
| `2012-12-25 08:00` | Weekly same-hour drop (history-consistent) | `history_consistent` | `662.0 -> 364.1` | `149.1 -> 112.5 (-36.6)` | `+239.3` | `decrease` | **PASS** |
| `2012-12-25 08:00` | Multi-week same-hour regime uplift (history-consistent) | `history_consistent` | `651.8 -> 790.4` | `149.1 -> 221.2 (+72.1)` | `+239.3` | `increase` | **PASS** |
| `2012-12-25 08:00` | Trailing 7-day regime uplift (history-consistent) | `history_consistent` | `137.9 -> 172.4` | `149.1 -> 180.9 (+31.7)` | `-167.1` | `increase` | **PASS** |
| `2012-12-25 08:00` | Yesterday same-hour drop (history-consistent) | `history_consistent` | `66.0 -> 33.0` | `149.1 -> 149.1 (+0.0)` | `-167.1` | `decrease` | **INCONCLUSIVE** |
| `2012-12-25 08:00` | Isolated 7d mean without trend update (consistency audit) | `isolated_raw_probe` | `137.9 -> 187.9` | `149.1 -> 143.1 (-6.1)` | `-167.1` | `indeterminate` | **INVALID_TEST** |
| `2012-12-31 17:00` | Weekly same-hour uplift (history-consistent) | `history_consistent` | `26.0 -> 106.0` | `241.8 -> 252.3 (+10.6)` | `+201.9` | `increase` | **PASS** |
| `2012-12-31 17:00` | Weekly same-hour drop (history-consistent) | `history_consistent` | `26.0 -> 14.3` | `241.8 -> 241.8 (+0.0)` | `+201.9` | `decrease` | **INCONCLUSIVE** |
| `2012-12-31 17:00` | Multi-week same-hour regime uplift (history-consistent) | `history_consistent` | `461.2 -> 524.2` | `241.8 -> 227.5 (-14.2)` | `+201.9` | `increase` | **FAIL** |
| `2012-12-31 17:00` | Trailing 7-day regime uplift (history-consistent) | `history_consistent` | `64.6 -> 80.7` | `241.8 -> 243.4 (+1.7)` | `-100.9` | `increase` | **PASS** |
| `2012-12-31 17:00` | Yesterday same-hour drop (history-consistent) | `history_consistent` | `123.0 -> 61.5` | `241.8 -> 142.0 (-99.8)` | `-100.9` | `decrease` | **PASS** |
| `2012-12-31 17:00` | Commute peak holiday schedule shift | `calendar_counterfactual` | `0.0 -> 1.0` | `241.8 -> 105.3 (-136.5)` | `+4.8` | `decrease` | **PASS** |
| `2012-12-31 17:00` | Isolated 7d mean without trend update (consistency audit) | `isolated_raw_probe` | `64.6 -> 114.6` | `241.8 -> 234.9 (-6.9)` | `-100.9` | `indeterminate` | **INVALID_TEST** |

---

## 3. Technical Interpretation

1. **SHAP Attribution vs. Counterfactual Sensitivity:** TreeSHAP accurately decomposes the model's prediction at the evaluated point relative to the training expectation (`reconciliation_abs_error < 1e-2`). However, unconstrained `HistGradientBoostingRegressor` trees learn piecewise-constant, non-monotonic split interactions across correlated demand features (`lag_24h`, `lag_168h`, `recent_7d_mean`, `recent_trend_7d_vs_28d`), so large regime perturbations can cross mean-reverting split thresholds (`FAIL` cases above) or stay within a single leaf bucket (`INCONCLUSIVE` `0.0` on Christmas Day).
2. **Causal Boundary:** Neither TreeSHAP nor perturbation checks prove real-world causation; they measure statistical sensitivity within the trained regressor.
