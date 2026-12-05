# Demo Video Recording Pre-Flight Checklist

Verify every item below before recording your 3–5 minute walkthrough (`demo/demo_script.md`):

- [ ] **Environment & Data Verified:** Run `uv sync --locked --dev` and verify `data/raw/hour.csv` + `artifacts/evaluation/pretest_residual_calibrator.joblib` exist.
- [ ] **Start FastAPI Backend (Terminal 1):**
  ```powershell
  uv run python scripts/run_api.py
  ```
  Confirm `http://127.0.0.1:8000/health` returns `"status": "ok"`.
- [ ] **Start Streamlit Dashboard (Terminal 2):**
  ```powershell
  $env:MOBILITY_API_BASE_URL = "http://127.0.0.1:8000"
  uv run streamlit run app/Home.py --server.port 8501
  ```
- [ ] **Display Resolution:** Set browser window to `1280x720` or `1440x900` (100% zoom) so KPI cards, Plotly charts, and tables render cleanly without truncation.
- [ ] **Clean Session State:** Optionally delete `artifacts/local_mobility_dev.db` prior to recording if you want a fresh scenario ledger on `Operator Planning`.
- [ ] **Check Pacing Against All 6 Required Demos (`04:15` target):**
  1. `0:30–1:15`: Normal working day (`2012-12-04`) + Baseline model switch
  2. `1:15–1:55`: Unusual holiday day (`2012-12-25` High Uncertainty banner)
  3. `1:55–2:40`: Operator Planning (`01_Operator_Planning`) shortage/surplus scenario persistence
  4. `2:40–3:15`: Model Laboratory (`02_Model_Laboratory`) 28d accuracy & pre-test tuning
  5. `3:15–3:50`: Explanation & Trust (`03_Explanation_and_Trust`) FastAPI live perturbation test
  6. `3:50–4:15`: Read verbatim leakage prevention statement
- [ ] **Post-Recording Update:** Paste the published recording URL into [`demo/video_link.md`](video_link.md) and [`README.md`](../README.md).
