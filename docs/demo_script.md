# 3–5 Minute Demo Video Script

**Target Duration:** ~4 minutes (`03:30` – `04:30`)  
**Setup:** Launch the dashboard via `uv run streamlit run app/Home.py` at 1280×720 or 1920×1080 resolution with browser zoom at 100%.

---

## Segment 1 — Problem, Leakage Statement & Normal Working Day (`0:00 – 0:55`)
- **Action:** Show `Home.py` (Forecast Explorer) with a normal working day selected (e.g., `2012-12-04 (Tue)`) and **Gradient Boosting Forecaster (Selected Best Model)** active.
- **Narration:**
  - Introduce the **Mobility Demand Modeling System**: built for city bike-share operations staff to plan fleet readiness 24 hours ahead.
  - Emphasize the **strict forecast-origin contract**: every hourly prediction from `00:00` to `23:00` is generated at `23:00` the evening before. Target-day actual demand never enters later hours, and observed target-day weather is excluded because real operators do not have perfect future weather observations.
  - Point out the bimodal commuter peaks (`08:00`, `17:00`, `18:00`), the **Top 3 Peak-Hour Table**, plain-language **Daily & Peak Explanations**, and **Operational Recommendations** (explicitly scoped to aggregate network demand, not individual stations).

## Segment 2 — Dynamic Model Switch (`0:55 – 1:40`)
- **Action:** Switch the sidebar **Forecasting Model** selector from `Gradient Boosting Forecaster` to `Same-Hour Last Week Baseline`.
- **Narration:**
  - Show that the 24-hour forecast curve, 28-day test MAE/RMSE metrics, peak table, operational recommendations, and **explanations** all update immediately.
  - Point out that the baseline explanation explicitly cites the exact timestamp copied from seven days earlier rather than displaying fake feature attributions.
  - Switch back to `Gradient Boosting Forecaster` (or briefly show `Classical Multi-Seasonal Benchmark`).

## Segment 3 — Unusual Public Holiday & Uncertainty (`1:40 – 2:30`)
- **Action:** Select `2012-12-25 (Tue) — Public Holiday` (Christmas Day) in the Date Picker.
- **Narration:**
  - Highlight the **High Uncertainty** banner triggered strictly from forecast-time information (scheduled public holiday with sparse historical holiday coverage), without inspecting target-day actuals or weather.
  - Show how the ML model adjusts downward compared to a typical Tuesday and why the uncertainty band and operational guidance advise monitoring early-day pace.

## Segment 4 — Model Comparison & Tuning Evidence (`2:30 – 3:20`)
- **Action:** Open **Model Comparison** (`1_Model_Comparison`) page.
- **Narration:**
  - Walk through the untouched 28-day rolling test comparison table and bar chart across all three model families (Seasonal Naive Baseline, Tuned HistGBR, Classical MSTL+ARIMA), highlighting MAE, RMSE, and total CPU runtime well under the 10-minute budget.
  - Scroll briefly to the **Pre-Test Chronological Tuning** table showing the three tuned dimensions (history length `365d`, lag set, and tree complexity) evaluated prior to touching the test window.

## Segment 5 — Explanation Validation (`3:20 – 4:10`)
- **Action:** Open **Explanation Validation** (`2_Explanation_Validation`) page.
- **Narration:**
  - Show the persisted counterfactual perturbation test results across representative test days and run a quick live perturbation slider adjustment (e.g., `+25%` on previous-week demand) to demonstrate that the prediction shifts in the stated direction.
  - Close by noting the non-causal distinction (attributions reflect model sensitivity, not causal interventions) and pointing to the **Methodology & Reliability** page.
