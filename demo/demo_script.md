# 3–5 Minute Demo Video Script (Final Integrated Platform)

**Target Duration:** `04:15` (fits the official 3–5 minute rubric)  
**Setup Running Locally:**
- Terminal 1: FastAPI backend (`uv run python scripts/run_api.py`, `:8000`)
- Terminal 2: 4-page Streamlit app (`$env:MOBILITY_API_BASE_URL="http://127.0.0.1:8000"; uv run streamlit run app/Home.py`, `:8501`)

---

## 0:00–0:35 — 1. Problem Overview & Forecast Integrity / Leakage Prevention
- Open **Forecast Explorer** (`app/Home.py`). Point out the single `(D - 1) 23:00` forecast origin contract banner in the sidebar, plus the live FastAPI Backend status badge (`ok`) and persisted **Forecast Run ID**.
- Explain briefly: city-wide hourly predictions (`00:00–23:00`) are generated strictly before midnight with target-day demand (`cnt`) and target-day weather (`temp`, `hum`, `weathersit`) excluded to prevent future leakage.

## 0:35–1:25 — 2 & 3. Normal Working Day & Top-3 Peaks + Explanations
- Keep `2012-12-04 (Tue)` with **`HistGBR (Selected Best Model)`** active (`MAE 41.11 / RMSE 68.28`, `86.42%` 28d holdout 80% coverage).
- Walk through:
  - Daily predicted vs. typical 56-day comparable reference KPI (`delta` shown directly).
  - The 24-hour **Predicted vs. Observed Actual** Plotly chart with shaded 80% pre-test prediction interval.
  - The **Top 3 Predicted Peak Hours** table (`Rank`, `Hour Window`, `Predicted`, `Typical Ref`, `Delta`) paired with **Daily** and **Top 3 Peak-Hour Explanations** translated into plain English from grouped TreeSHAP.

## 1:25–2:00 — 4. Switching to Seasonal Naive Baseline
- Switch sidebar **Forecasting Model** selector to **`Seasonal Naive Baseline (t-168h)`**.
- Point out that three components update together immediately via FastAPI:
  1. The 24-hour curve and Top-3 peak forecasts change.
  2. Holdout accuracy updates to the baseline benchmark (`62.88` MAE / `110.18` RMSE).
  3. Explanations switch cleanly from TreeSHAP to citing the exact `t - 168h` timestamp lookup rule.

## 2:00–2:35 — 5. Unusual Holiday (`2012-12-25`)
- Switch **Forecasting Model** back to **`HistGBR (Selected Best Model)`** and select **`2012-12-25 (Tue) — Public Holiday`** (Christmas Day).
- Highlight the **High Uncertainty** banner triggered strictly from forecast-time calendar support (`holiday=1` and sparse historical holiday count), and note how `HistGBR` cuts holiday error by **82.1%** (`35.34` MAE vs. `197.35` baseline) while preserving honest uncertainty limits.

## 2:35–3:25 — 6. Model Comparison, Tuning Evidence & Operator Planning
- Open **`Model Laboratory`** (`02_Model_Laboratory`): show all three approaches (`HistGBR 41.11`, `SeasonalNaive 62.88`, `MSTL+ARIMA 67.39`), Runtime vs. Accuracy (`199.46s` frozen CPU `< 600s`), the 14 pre-test tuning runs (`TUNE-C4` winner `val_mae = 56.14`), and the live `/models` FastAPI registry.
- Briefly open **`Operator Planning`** (`01_Operator_Planning`): click **"Save Hypothetical Shortage Scenario"** (`+35%`) showing persisted hypothetical stress-testing (`is_hypothetical = true`) strictly scoped to city-wide aggregate fleet capacity without inventing station dock inventories.

## 3:25–4:00 — 7. Live Counterfactual Validation (`03_Explanation_and_Trust`)
- Open **`Explanation & Trust`** (`03_Explanation_and_Trust`): point out the persisted offline audit totals (`14 PASS, 8 FAIL, 1 INCONCLUSIVE, 4 INVALID_TEST` — `63.6%` valid conclusive rate).
- In the live counterfactual control, select `lag_168h` (`+25%`) — executed through FastAPI `POST /forecasts/{id}/perturbations` — showing the **Cited Explanation Factor** (`TreeSHAP`), **Original vs. Perturbed Prediction**, **Delta**, **Status**, and explicit **Agreement / Disagreement** verdict (optionally test `recent_7d_mean` or `SeasonalNaive + holiday` to show honest disagreement/`INCONCLUSIVE` reporting).

## 4:00–4:25 — Mandatory Spoken Leakage Statement
Read clearly on camera:

> "Each forecast is generated at the previous day's 23:00 forecast origin. All 24 hourly predictions are produced using only information available at that time. Target-day demand and observed target-day weather are not used as forecast inputs. Previously completed days become available to later forecast origins only after they have occurred."
