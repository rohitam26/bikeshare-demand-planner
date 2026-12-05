"""Page 3: Explanation & Trust — Attribution, Counterfactual Validation, Calibration & Policy."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from components.state import (
    MODEL_LABELS,
    get_day_forecast_package,
    load_calibrator,
    load_dataset_and_dates,
    load_evaluation_summary,
    load_explanation_validation_json,
)
from mobility_demand.config import DEFAULT_CONFIG
from mobility_demand.explainability import validate_histgbr_perturbations
from mobility_demand.features.builder import build_features
from mobility_demand.features.contract import FEATURE_AVAILABILITY_CATALOG
from mobility_demand.forecasting.prediction_service import build_tuned_histgbr_from_summary
from mobility_demand.forecasting.splits import get_forecast_origin

st.set_page_config(page_title="Explanation & Trust | Mobility Demand", layout="wide")

st.title("Explanation, Validation & Trust Center")
st.caption(
    "Distinguishes model-specific attribution, historical comparison, counterfactual sensitivity, "
    "validated vs. inconclusive claims, and forecast-time governance."
)

eval_summary = load_evaluation_summary()
persisted = load_explanation_validation_json()

try:
    full_df, test_dates = load_dataset_and_dates()
    load_calibrator()
except FileNotFoundError as exc:
    st.error(str(exc))
    st.info(
        "Run `uv run python scripts/download_data.py` and `uv run python scripts/run_evaluation.py` first."
    )
    st.stop()

with st.sidebar:
    st.header("Inspection Controls")
    inspect_date = st.selectbox("Test Date", options=test_dates, index=0)
    inspect_model = st.selectbox(
        "Model to Inspect",
        options=list(MODEL_LABELS.keys()),
        index=0,
        format_func=lambda k: MODEL_LABELS[k],
    )

pkg = get_day_forecast_package(inspect_date, inspect_model)
exp = pkg.explanation
rel = pkg.reliability

st.subheader(f"1. Model Attribution vs. Historical Comparison — {MODEL_LABELS[inspect_model]}")
c_attr, c_hist = st.columns(2)
with c_attr:
    st.info(
        "**Model Attribution (What the model weighted):** "
        f"Quantifies how the selected `{exp.selected_model}` model shifted its forecast "
        "relative to its internal baseline. Attribution is statistical, not causal."
    )
with c_hist:
    st.info(
        "**Historical Comparison (Operational benchmark):** "
        f"Predicted daily total (`{exp.predicted_daily_total:,.0f}`) vs. comparable 56-day "
        f"pre-origin day-type average (`{exp.comparable_reference_total:,.0f}`, "
        f"delta `{exp.difference_from_reference:+,.0f}`)."
    )

st.write(exp.daily_summary_text)

ev_col1, ev_col2 = st.columns(2)
with ev_col1:
    st.markdown("**Daily Contribution Evidence**")
    daily_ev_df = pd.DataFrame([e.model_dump() for e in exp.daily_evidences])
    if not daily_ev_df.empty:
        st.dataframe(
            daily_ev_df[
                [
                    "human_label",
                    "direction",
                    "contribution_estimate",
                    "reference_value",
                    "evidence_method",
                ]
            ],
            width="stretch",
            hide_index=True,
        )
with ev_col2:
    st.markdown("**Top-3 Peak-Hour Evidence**")
    peak_ev_rows = []
    for peak in exp.peak_hours:
        for ev in peak.evidences[:2]:
            peak_ev_rows.append(
                {
                    "Hour": f"{peak.hour:02d}:00",
                    "Predicted": peak.predicted_demand,
                    "Factor": ev.human_label,
                    "Direction": ev.direction,
                    "Contribution": ev.contribution_estimate,
                    "Method": ev.evidence_method,
                }
            )
    if peak_ev_rows:
        st.dataframe(pd.DataFrame(peak_ev_rows), width="stretch", hide_index=True)

st.caption(exp.non_causal_disclaimer)

st.markdown("---")
st.subheader("2. Counterfactual Sensitivity & Claim Validation")
st.caption(
    "History-consistent checks modify pre-origin demand and rebuild all dependent lags and "
    "rolling features via `build_features`. Isolated probes that leave derived features "
    "inconsistent are explicitly classified as INVALID_TEST; zero tree-plateau shifts are INCONCLUSIVE."
)

if persisted and "reports" in persisted:
    rows = []
    for rep in persisted["reports"]:
        for item in rep["results"]:
            rows.append(
                {
                    "Date": rep["forecast_date"],
                    "Timestamp": item.get("target_timestamp", ""),
                    "Check": item["check_name"],
                    "Mode": item.get("perturbation_mode", ""),
                    "Orig Val": item["original_value"],
                    "Pert Val": item["perturbed_value"],
                    "Orig Pred": item["original_prediction"],
                    "New Pred": item["new_prediction"],
                    "Delta": item["prediction_delta"],
                    "SHAP": item.get("original_shap_contribution", 0.0),
                    "Expected": item["expected_direction"],
                    "Observed": item["observed_direction"],
                    "Status": item.get("status", "PASS" if item["passed"] else "FAIL"),
                }
            )
    if rows:
        df_rows = pd.DataFrame(rows)
        s_counts = df_rows["Status"].value_counts().to_dict()
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Validated (PASS)", int(s_counts.get("PASS", 0)))
        k2.metric("Contradicted (FAIL)", int(s_counts.get("FAIL", 0)))
        k3.metric("Inconclusive (Plateau)", int(s_counts.get("INCONCLUSIVE", 0)))
        k4.metric("Invalid Isolated Probes", int(s_counts.get("INVALID_TEST", 0)))
        st.dataframe(df_rows, width="stretch", hide_index=True)

shift_pct = st.slider(
    "Live History-Consistent Perturbation: Shift Previous-Week Same-Hour Demand (%)",
    min_value=-50,
    max_value=50,
    value=25,
    step=5,
)
with st.spinner("Rebuilding history-consistent features and running live perturbation checks..."):
    origin = get_forecast_origin(inspect_date)
    work = full_df.copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"])
    history = work[work["timestamp"] <= origin].copy()
    ml_model = build_tuned_histgbr_from_summary(random_seed=DEFAULT_CONFIG.random_seed).fit(
        history, origin
    )
    ml_fc = ml_model.predict_day(history, inspect_date, origin)
    features_df = ml_fc.metadata["features"].copy()
    peak_idx = int(np.argmax(ml_fc.predictions))
    peak_ts = pd.Timestamp(ml_fc.timestamps[peak_idx])
    orig_pred = float(ml_fc.predictions[peak_idx])

    t_168 = peak_ts - pd.Timedelta(hours=168)
    mask_168 = history["timestamp"] == t_168
    if mask_168.any():
        orig_val = float(history.loc[mask_168, "cnt"].iloc[0])
        new_val = max(1.0, orig_val * (1.0 + shift_pct / 100.0))
        pert_hist = history.copy()
        pert_hist["cnt"] = pert_hist["cnt"].astype(float)
        pert_hist.loc[mask_168, "cnt"] = new_val
        rebuilt = build_features(
            history=pert_hist,
            target_timestamps=pd.DatetimeIndex([peak_ts]),
            forecast_origin=origin,
            config=ml_model.feature_config,
        )
        new_pred = float(np.clip(ml_model.estimator.predict(rebuilt.features)[0], 0.0, None))
        c1, c2, c3 = st.columns(3)
        c1.metric(
            f"Peak Hour ({peak_ts.hour:02d}:00) Previous-Week Demand",
            f"{new_val:.1f}",
            delta=f"{new_val - orig_val:+.1f} ({shift_pct:+d}%)",
        )
        c2.metric("Original Prediction", f"{orig_pred:.1f}")
        c3.metric("Perturbed Prediction", f"{new_pred:.1f}", delta=f"{new_pred - orig_pred:+.1f}")

    live_rep = validate_histgbr_perturbations(
        ml_model, features_df, ml_fc.timestamps, history=history
    )
    st.dataframe(
        pd.DataFrame([r.model_dump() for r in live_rep.results])[
            [
                "check_name",
                "perturbation_mode",
                "original_value",
                "perturbed_value",
                "original_prediction",
                "new_prediction",
                "prediction_delta",
                "original_shap_contribution",
                "status",
                "interpretation",
            ]
        ],
        width="stretch",
        hide_index=True,
    )

st.markdown("---")
st.subheader("3. Uncertainty Calibration & Forecast-Time Governance")
cal_info = eval_summary.get("pretest_calibration", {}) if eval_summary else {}
m1, m2, m3 = st.columns(3)
in_cov = cal_info.get("empirical_coverage_80")
oos_cov = cal_info.get("out_of_sample_test_coverage_80")
width_val = cal_info.get("out_of_sample_mean_interval_width")
m1.metric("Pre-Test 80% Interval Calibration Coverage", f"{in_cov:.1%}" if in_cov else "N/A")
m2.metric("Out-of-Sample 28-Day Test 80% Coverage", f"{oos_cov:.1%}" if oos_cov else "N/A")
m3.metric("Mean 80% Interval Width (Test)", f"{width_val:.1f} rentals/hr" if width_val else "N/A")

st.info(
    "**Reliability Status for Selected Date:** "
    f"`{rel.reliability_level}` — {rel.operator_message} "
    "(Empirical prediction intervals reflect historical residual spread, not a coverage guarantee.)"
)

col_l, col_r = st.columns(2)
with col_l:
    st.markdown(
        """
**Leakage & Weather Policy:**
- Single origin at `(D - 1) 23:00:00` for all 24 hours of day `D`.
- Observed target-day weather (`temp`, `atemp`, `hum`, `windspeed`, `weathersit`) and target counts (`casual`, `registered`, `cnt`) are **excluded** at forecast time.
- Limitations: sudden unpredicted weather shifts, sparse holidays, and aggregate network-wide granularity (no station-level inventory).
        """
    )
with col_r:
    avail_rows = [
        {"Feature / Column": k, "Forecast-Time Status": v.value}
        for k, v in FEATURE_AVAILABILITY_CATALOG.items()
    ]
    st.dataframe(pd.DataFrame(avail_rows), width="stretch", height=240, hide_index=True)
