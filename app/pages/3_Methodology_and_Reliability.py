"""Methodology, Leakage Safeguards, and Reliability Documentation View."""

from __future__ import annotations

import streamlit as st

from components.state import load_evaluation_summary

st.set_page_config(page_title="Methodology & Reliability | Mobility Demand", layout="wide")

st.title("Methodology, Leakage Prevention & Reliability")

eval_summary = load_evaluation_summary()

col1, col2 = st.columns(2)

with col1:
    st.subheader("1. Forecast-Origin Contract")
    st.markdown(
        """
- **Single daily origin:** All 24 hourly predictions (`00:00`–`23:00`) for target day $D$ are generated simultaneously from forecast origin $(D - 1)\\ 23{:}00{:}00$.
- **No intra-day leakage:** Actual rentals at `09:00` on day $D$ never enter features for `17:00` or `23:00` on day $D$. All demand lags are $\\ge 24$ hours.
- **Timestamp-indexed lookups:** Missing historical hours (165 gaps across 2011–2012) are handled via exact timestamp lookup with deterministic pre-origin fallbacks, never positional `.shift()`.
        """
    )

    st.subheader("2. Explicit Weather Treatment")
    st.markdown(
        """
- The UCI Bike Sharing dataset records **observed weather**, not archived day-ahead weather forecasts.
- Therefore, target-day observed temperature, humidity, wind speed, and weather condition are **excluded** from primary operational model features.
- **Operational implication:** Sudden unpredicted weather shocks (storms, unseasonal heat/cold) are a primary source of residual variance.
        """
    )

with col2:
    st.subheader("3. Explainability & Model Fidelity")
    st.markdown(
        """
- **Gradient Boosting Forecaster:** Uses exact `TreeExplainer` (TreeSHAP) grouped into human-readable concepts (*Time of day*, *Day of week and holiday schedule*, *Demand at this hour during previous weeks*, *Demand observed during recent days*). Additive contributions reconcile to the model's expected baseline.
- **Seasonal Naive Baseline:** Explained strictly from its exact `t - 168h` lookup timestamp and value (no synthetic SHAP values).
- **Classical MSTL + ARIMA:** Explained directly from its additive daily (`24h`), weekly (`168h`), and trend components.
- **Non-causal boundary:** Explanations quantify how the forecasting model uses historical inputs; they do not prove real-world causation.
        """
    )

    st.subheader("4. Uncertainty & System Scope")
    cal_info = eval_summary.get("pretest_calibration", {}) if eval_summary else {}
    cov = cal_info.get("empirical_coverage_80")
    cov_text = f"{cov:.1%}" if isinstance(cov, (int, float)) else "N/A"
    st.markdown(
        f"""
- **Residual intervals:** Calibrated strictly on pre-test chronological validation residuals (observed in-calibration 80% coverage: `{cov_text}`).
- **Unusual-day warnings:** Triggered solely from forecast-time-available signals (public holiday schedule, sparse seasonal/weekday support, elevated pre-origin volatility).
- **Aggregate scope limit:** Forecasts estimate total network hourly rentals. Station-level dock shortages and truck routing cannot be inferred from aggregate city totals.
        """
    )
