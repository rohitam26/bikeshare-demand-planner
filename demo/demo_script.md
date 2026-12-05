# 3–5 Minute Demo Video Script (Final Integrated Platform)

**Target Duration:** ~4 minutes (`04:15`)  
**Required Modes Running:**
1. FastAPI backend (`uv run python scripts/run_api.py` on port `8000`)
2. Streamlit 4-page dashboard (`MOBILITY_API_BASE_URL=http://127.0.0.1:8000 uv run streamlit run app/Home.py`)  
*(Alternatively single-process in-process ASGI mode via `uv run streamlit run app/Home.py`.)*

---

## 0:00–0:30 — Problem & Architecture Introduction
- State the planning goal: every night at `23:00`, city bike-share coordinators need trustworthy next-day hourly demand forecasts (`00:00`–`23:00`), uncertainty bands, and peak-prep schedules.
- Show **Forecast Explorer (`Home.py`)**, highlighting the sidebar badge showing **Live FastAPI Backend (`ok`, `sqlite`/`postgresql`)** and persisted **Forecast Run ID**.

## 0:30–1:15 — Flow 1 & 2: Normal Working Day vs. Baseline Model Switch
- **Demo 1 (Normal Day):** Keep `2012-12-04 (Tue)` with **`HistGBR (Selected Best Model)`** active (`MAE 41.11 / RMSE 68.28`, `86.42%` 28d holdout coverage). Point out the 24-hour curve vs. observed actuals, Top-3 Peak Hours (`08:00`, `17:00`, `18:00`), plain-language TreeSHAP drivers, and typical 56-day reference comparison.
- **Demo 2 (Model Switch):** Switch sidebar **Forecasting Model** to **`Seasonal Naive Baseline (t-168h)`**. Show how predictions, holdout MAE/RMSE (`62.88 / 110.18`), explanations (now citing exact `t - 168h` timestamps rather than TreeSHAP), and peak rankings switch instantaneously via FastAPI.
- Briefly select `HistGBR` back, or toggle `2013-01-01 (Future)` showing `"Future / Unavailable"` with zero fabricated ground truth.

## 1:15–1:55 — Flow 3: Unusual Holiday Day (`2012-12-25`)
- Select **`2012-12-25 (Tue) — Public Holiday`** (Christmas Day) under `HistGBR`.
- Highlight the **High Uncertainty** warning triggered strictly from known-ahead holiday calendar schedule (`holiday=1`), and note how `HistGBR` cuts Christmas Day error by **82.1%** (`35.34` MAE vs. `197.35` Seasonal Naive).

## 1:55–2:40 — Flow 4: Operator Planning (`01_Operator_Planning`)
- Open **`Operator Planning`** in the sidebar.
- Show top peak windows, preparation windows (`T - 1h`), and overnight/midday rebalancing staging windows.
- Click **"Save Hypothetical Shortage Scenario"** (`+35%` surge) and **"Save Hypothetical Surplus Scenario"** (`-25%` soft demand) to persist both via FastAPI `POST /scenarios` into the bottom ledger (`is_hypothetical = True`). Emphasize the scope boundary: *city-wide aggregate demand only; no fabricated station dock counts*.

## 2:40–3:15 — Flow 5: Model Laboratory (`02_Model_Laboratory`)
- Open **`Model Laboratory`**.
- Walk through the untouched 28-day holdout table (`HistGBR 41.11`, `Seasonal Naive 62.88`, `MSTL+ARIMA 67.39`), Runtime vs. Accuracy plot (`199.46s` frozen / `< 600s` CPU budget), 14 pre-test tuning runs (`TUNE-C4`), and live `/models` FastAPI catalog.

## 3:15–3:50 — Flow 6: Explanation & Trust FastAPI Perturbation Test (`03_Explanation_and_Trust`)
- Open **`Explanation & Trust`**.
- Inspect daily/peak attribution evidence vs. 56-day historical benchmark (`EX-01` persisted cleanly) and the honest offline counterfactual table (`14 PASS, 8 FAIL, 1 INCONCLUSIVE, 4 INVALID_TEST`).
- Adjust the interactive perturbation selector (`Previous-Week Same-Hour Demand`, shift `+25%` or `-25%`) — executed live through FastAPI `POST /forecasts/{id}/perturbations` — showing updated probe metrics and validation outcome.

## 3:50–4:15 — Mandatory Leakage Statement
Read clearly verbatim on camera:

> "Each forecast is generated at the previous day's 23:00 forecast origin. All 24 hourly predictions are produced using only information available at that time. Target-day demand and observed target-day weather are not used as forecast inputs. Previously completed days become available to later forecast origins only after they have occurred."
