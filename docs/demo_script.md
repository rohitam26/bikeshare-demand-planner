# 3–5 Minute Demo Video Script

**Target Duration:** ~4 minutes (`04:20`)

**Setup:** Launch `uv run streamlit run app/Home.py` at `1280x720` or `1920x1080` resolution (100% browser zoom).

---

## 0:00–0:30 — Introduction
- Explain the city bike-share operational planning problem: operations teams need reliable 24-hour-ahead hourly demand forecasts each evening before morning/evening commute surges.
- Introduce **Mobility Demand Modeling System** on the **Forecast Explorer** page (`Home.py`).

## 0:30–1:15 — Normal Test Day
- Select a normal working test day (e.g., `2012-12-04 (Tue)`) with **Gradient Boosting Forecaster (Selected Best Model)** active.
- Walk through the 24-hour predicted vs. actual chart with the pre-test calibrated 80% prediction interval, Expected Peak Hour KPI, Top-3 Peak-Hour table, plain-language explanations, and aggregate operational recommendations.

## 1:15–1:55 — Model Switching
- Switch the **Forecasting Model** selector from `Gradient Boosting Forecaster` to `Same-Hour Last Week Baseline`.
- Show that the 24-hour chart, 28-day MAE/RMSE metrics (`41.11` -> `62.88`), peak ranking, recommendations, and explanations update immediately (baseline cites exact `t - 168h` timestamps rather than synthetic SHAP values).
- Switch back to `Gradient Boosting Forecaster` (or briefly show a future date `2013-01-01` displaying `Future / Unavailable` with no fabricated actuals).

## 1:55–2:35 — Unusual Public Holiday
- Select `2012-12-25 (Tue) — Public Holiday` (Christmas Day).
- Highlight the **High Uncertainty** banner triggered strictly from forecast-time calendar support (`holiday=1`), and show how `HistGBR` cuts holiday MAE by 82.1% (`35.34` vs `197.35` baseline) while communicating uncertainty honestly.

## 2:35–3:15 — Model Laboratory (Model Comparison)
- Navigate to **Model Laboratory** (`01_Model_Laboratory`).
- Show the 28-day MAE, RMSE, CPU runtime (`318.73s` total `< 600s`), Runtime vs. Accuracy trade-off scatter, classical screening notes, pre-test chronological tuning results (`TUNE-C4`), and model selection justification.

## 3:15–3:50 — Explanation Validation
- Navigate to **Explanation & Trust** (`02_Explanation_and_Trust`).
- Show the persisted counterfactual perturbation results (`reports/explanation_validation.json`) and adjust the live perturbation slider (`+25%` previous-week demand) to show the original vs. modified prediction and honest sensitivity validation outcome.

## 3:50–4:20 — Leakage Statement
Read clearly on camera:

> "Each forecast is generated at the previous day's 23:00 forecast origin. All 24 hourly predictions are produced using only information available at that time. Target-day demand and observed target-day weather are not used as forecast inputs. Previously completed days become available to later forecast origins only after they have occurred."
