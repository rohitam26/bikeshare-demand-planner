# Explanation Validation Report (Counterfactual Perturbations)

**Script:** `uv run python scripts/run_explanation_validation.py`  
**Artifact:** `reports/explanation_validation.json`  
**Evaluated Test Dates:** `2012-12-04`, `2012-12-14`, `2012-12-25` (Christmas Day), `2012-12-31`  
**Overall Measured Result:** `13 / 27` checks passed (`48.1%`)

---

## Observed Findings by Perturbation Category

1. **Calendar Schedule Counterfactual (`holiday: 0 -> 1`, `workingday: 1 -> 0` at commute peak):**
   - **3 / 3 PASS (`100%`):**
     - `2012-12-04 08:00`: `646.1 -> 388.4` (`-257.8` rentals)
     - `2012-12-14 08:00`: `663.0 -> 479.4` (`-183.5` rentals)
     - `2012-12-31 17:00`: `367.9 -> 232.9` (`-135.1` rentals)
   - Demonstrates strong, consistent model sensitivity to known-in-advance holiday schedules.

2. **Yesterday Same-Hour Drop (`lag_24h * 0.5`):**
   - **2 / 4 PASS:** Large expected drops on normal working days (`-62.3` on Dec 4, `-61.3` on Dec 14), near-zero sensitivity (`0.0`, `-0.5`) on Christmas Day and Dec 31 where holiday/low-demand branches dominate.

3. **Weekly Demand Anchors (`lag_168h` isolated vs. coherent weekly group) & Recent 7-Day Mean:**
   - **Honest Disagreements Observed:**
     - Isolated `recent_7d_mean` uplift (`+30%`) produced negative deltas (`-32.6` on Dec 4, `-65.0` on Dec 14) because perturbing `recent_7d_mean` without updating `recent_trend_7d_vs_28d` or `same_hour_rolling_mean_4w` creates off-manifold feature combinations and exploits non-monotonic tree splits.
     - Coherent weekly group uplift passed on `2012-12-04` (`+8.3`) and `2012-12-25` (`+101.9`), plateaued (`0.0`) on `2012-12-14` (where `lag_24h=679` already saturated the top tree bucket), and reversed (`-136.0`) on `2012-12-31`.

## Engineering Interpretation

Unconstrained gradient-boosted trees (`HistGradientBoostingRegressor`) optimize squared error via piecewise-constant splits and can learn **non-monotonic threshold interactions** across correlated lag and rolling features. TreeSHAP faithfully explains what the model *actually learned* locally, even when local partial perturbations exhibit step plateaus or non-monotonic reversals. If strict monotonicity wrt. historical demand lags is desired in future iterations, scikit-learn's `monotonic_cst` parameter can enforce monotonic constraints at training time.
