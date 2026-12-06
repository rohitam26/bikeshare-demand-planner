# Demo Video Recording Pre-Flight Checklist

Verify these steps before recording [`demo/demo_script.md`](demo_script.md):

- [ ] **Clean Environment:** Confirm `uv sync --locked --dev` is up to date and `data/raw/hour.csv` + `artifacts/evaluation/pretest_residual_calibrator.joblib` are present.
- [ ] **Start FastAPI Backend (Terminal 1):**
  ```powershell
  uv run python scripts/run_api.py
  ```
  Verify `http://127.0.0.1:8000/health` returns `"status": "ok"`.
- [ ] **Start 4-Page Streamlit Dashboard (Terminal 2):**
  ```powershell
  $env:MOBILITY_API_BASE_URL = "http://127.0.0.1:8000"
  uv run streamlit run app/Home.py --server.port 8501
  ```
- [ ] **Viewport:** Size browser to `1280x720` or `1440x900` at 100% zoom so sidebar controls, 3+3 KPI rows, charts, and tables render cleanly.
- [ ] **Warm Session / Scenario State (Optional):** Run `Remove-Item artifacts\local_mobility_dev.db -ErrorAction SilentlyContinue` before launching Terminal 1 if you want an empty scenario ledger prior to clicking the Shortage button.
- [ ] **Verify All 7 Demo Checkpoints (`04:25` max, inside 3–5 min window):**
  1. `0:00–0:35`: Forecast integrity, `(D-1) 23:00` origin & API badge
  2. `0:35–1:25`: Normal workday (`2012-12-04`) + chart, 80% interval, Top-3 peaks & plain-language explanations
  3. `1:25–2:00`: Switch model -> `Seasonal Naive Baseline` (updated forecast, MAE/RMSE, and lookup explanation)
  4. `2:00–2:35`: Switch back to `HistGBR` -> Holiday `2012-12-25` (`High Uncertainty` alert)
  5. `2:35–3:25`: `Model Laboratory` comparison/tuning (`14` runs, `TUNE-C4`) + `Operator Planning` shortage stress test
  6. `3:25–4:00`: `Explanation & Trust` live FastAPI counterfactual (`lag_168h +25%` agreement verdict)
  7. `4:00–4:25`: Read verbatim leakage prevention statement
- [ ] **After Recording:** Paste the verified recording URL into [`demo/video_link.md`](video_link.md) and [`README.md`](../README.md).
