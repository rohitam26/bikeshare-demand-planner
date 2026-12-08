# 4:15 Demo Video Script (Live Streamlit Walkthrough — Zero Slides)

**Target Duration:** `04:15` (covers all 6 rubric beats inside the running 4-page Streamlit app)

**Local Launch:**
- Terminal 1: `uv run python scripts/run_api.py` (`127.0.0.1:8000`)
- Terminal 2: `$env:MOBILITY_API_BASE_URL="http://127.0.0.1:8000"; uv run streamlit run app/Home.py` (`127.0.0.1:8501`)

---

## Beat 1 (0:00–1:10) — Normal Workday (`2012-12-14`), Peaks, Explanations & Rebalancing Action
- On **Forecast Explorer** (`app/Home.py`), point out the `(D - 1) 23:00` origin contract and live FastAPI health status in the sidebar, then click the preset button **`Normal Workday (Dec 14)`**.
- **Read / Speak:**
  > "This is the Bike-Share Demand Planner running live on a normal winter workday, Friday December 14, 2012. Every hourly prediction from midnight to 11 PM was generated strictly from the previous evening's 11 PM origin. At the top, the `High Confidence` badge and VerifyMe gate confirm normal regime uncertainty. Looking at the four KPI cards and 24-hour chart with its shaded 80% empirical prediction interval, predicted demand closely tracks observed ridership through both rush hours.
  > Below the chart, the **Top 3 Peak Hours** table highlights `08:00 AM`, `17:00 (5:00 PM)`, and `18:00 (6:00 PM)` with exact 80% `[q10–q90]` bounds and typical-hour deltas. For the **Day-Level** and **Top 3 Peak-Hour Explanations**, TreeSHAP attributions translated with zero technical column names show why demand surges at commute hours compared to an average hour and how it compares to typical comparable workdays. Operationally, the rebalancing card translates this directly into a two-wave schedule: pre-position residential and metro-feeder hubs by `07:00 AM`, then clear downtown commercial docks by `03:00 PM` with an upper-bound peak contingency buffer."

---

## Beat 2 (1:10–1:45) — Live Switch to Weekly Baseline (`Seasonal Naive`)
- In the left sidebar, switch **Forecasting Model** to **`Seasonal Naive (Same Hour Last Week Baseline)`**.
- **Read / Speak:**
  > "Next, I switch the active model in the sidebar to `Seasonal Naive (Same Hour Last Week Baseline)`. Notice three updates happen simultaneously via FastAPI: first, the **28-Day Test Error Summary** card right below the selector shifts from `39.92 MAE / 65.41 RMSE` (`89.9%` Holdout coverage) worse to `62.88 MAE / 110.18 RMSE` (`84.9%` Holdout coverage), and Selected Day MAE & Coverage update immediately; second, the 24-hour forecast curve re-renders; and third, both the daily and peak-hour explanations rewrite themselves faithfully—dropping TreeSHAP and citing only the observed count from seven days earlier."

---

## Beat 3 (1:45–2:30) — Unusual Days: Christmas (`2012-12-25`) & `2012-12-24` / `2012-12-26` Failure Analysis
- Switch **Forecasting Model** back to **`HistGradientBoosting (Selected Best)`**, click **`Holiday (Dec 25)`**, then click **`Winter Weather (Dec 26)`** (and select `2012-12-24` briefly if desired).
- **Read / Speak:**
  > "Switching back to `HistGradientBoosting` and clicking the `Holiday (Dec 25)` preset triggers the consolidated `Lower Forecast Reliability — Unusual Day` warning banner and flips VerifyMe to `HUMAN DISPATCH REVIEW REQUIRED`. Because major holidays appear on fewer than 3% of historical training days, I surface explicit uncertainty warnings even though `HistGBR` cuts Christmas Day error by 88.4% (`22.86` MAE vs `197.35` baseline). Clicking `Winter Weather (Dec 26)`—or inspecting `2012-12-24` Christmas Eve—also triggers a single clear warning banner explaining two honest failure boundaries: severe unmodeled storms (`weathersit >= 3`, excluded at 11 PM prior) and UCI's calendar encoding of Dec 24 as a normal workday despite holiday travel drop-off, which motivates the flexible standby-van protocol."

---

## Beat 4 (2:30–3:15) — Live Counterfactual Validation & `+0 Bikes` Invariance (`03_Explanation_and_Trust.py`)
- Navigate to **`Explanation & Trust`** (`03_Explanation_and_Trust.py`).
- **Read / Speak:**
  > "To verify explanations are trustworthy rather than post-hoc storytelling, the 28-day audit reports `86.7%` concept-group directional sign match, a `0.9135` Pearson correlation between TreeSHAP deltas and live counterfactual shifts, `1.82e-12` max additivity error, and `0` raw variable name leaks across all `112` narratives.
  > Below, I run a live What-If check through FastAPI `POST /forecasts/{id}/perturbations` on `2012-12-04`: shifting **Pre-Origin Ridership Momentum** by `+20%` or overriding the **Holiday Schedule Flag** moves `HistGBR`'s 24-hour curve in the exact direction and scale claimed. When I switch the active model to **`Seasonal Naive`** while toggling tomorrow's holiday schedule, the **Actual Model Change** drops to **`+0 bikes`**, proving my explanation layer faithfully reflects that the baseline never uses calendar covariates."

---

## Beat 5 (3:15–3:45) — 3-Model Comparison, Tuning Evidence & Fleet Impact (`02_Model_Laboratory.py`)
- Navigate to **`Model Laboratory`** (`02_Model_Laboratory.py`).
- **Read / Speak:**
  > "In the Model Laboratory, all three approaches—`HistGradientBoosting` (`39.92` MAE / `65.41` RMSE), `Seasonal Naive` (`62.88`), and `Classical MSTL + ARIMA` (`67.39`)—complete 28 daily rolling refits cleanly on CPU (`93.91s` for `HistGBR`; `234.97s` total pipeline with per-model pre-test calibration), well under the 10-minute budget. All 19 tuning experiments were locked strictly before December 4 across four dimensions: rolling history window (`365d`), lag/rolling structure (`[24, 168, 336]` plus trailing stats), tree structure, and `150d` causal exponential recency weighting (`TUNE-R5`, `53.84` validation MAE). Quantifying physical fleet impact over the 28-day holdout, staging peak windows with the calibrated `q90` buffer cuts peak unmet rentals by `91.8%` (`1,781.0` down to `146.8`), while avoiding `4,388.6` unnecessary bike-hours on Christmas Day."

---

## Beat 6 (3:45–4:15) — Mandatory Leakage & 4-Regime Weather Realism Statement
- Scroll to **Section 4: Four-Regime Weather Realism Ablation** on `02_Model_Laboratory.py` and read clearly on camera:
  > "Each forecast is generated at the previous day's 23:00 forecast origin. All 24 hourly predictions are produced using only information available at that time; target-day demand and realized UCI target-day weather (`temp`, `hum`, `weathersit`) are never used as forecast inputs. As shown in the Four-Regime Weather Ablation table, my strict Zero-Sensor lock (`Regime A`) achieves `39.92 MAE` with zero external dependency and beats strictly pre-origin historical weather lags (`Regime B1`, `40.86 MAE`). Both `Regime B2` (`35.71 MAE` noisy-truth sensitivity proxy) and `Regime C` (`35.03 MAE` oracle bound) are strictly excluded from production because UCI does not archive true day-ahead NWP forecasts."
