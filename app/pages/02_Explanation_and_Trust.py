"""Page 3: Explanation & Trust — Attribution, Perturbation Validation, Calibration & Leakage Policy."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from components.state import (
    MODEL_LABELS,
    get_day_forecast_package,
    load_dataset_and_dates,
    load_evaluation_summary,
    load_explanation_validation_json,
)
from mobility_demand.config import DEFAULT_CONFIG
from mobility_demand.explainability import validate_histgbr_perturbations
from mobility_demand.features.contract import FEATURE_AVAILABILITY_CATALOG
from mobility_demand.forecasting.prediction_service import build_tuned_histgbr_from_summary
from mobility_demand.forecasting.splits import get_forecast_origin

st.set_page_config(page_title="Explanation & Trust | Mobility Demand", layout="wide")

st.title("Explanation, Validation & Trust Center")
st.caption(
    "Inspect model-specific evidence, counterfactual perturbation checks, "
    "pre-test interval calibration, and forecast-time feature governance."
)

eval_summary = load_evaluation_summary()
persisted = load_explanation_validation_json()

try:
    full_df, test_dates = load_dataset_and_dates()
except FileNotFoundError as exc:
    st.warning(str(exc))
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

st.subheader(f"1. Selected Model Explanation Evidence — {MODEL_LABELS[inspect_model]}")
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
st.subheader("2. Counterfactual Perturbation Validation")
if persisted and "reports" in persisted:
    rows = []
    for rep in persisted["reports"]:
        for item in rep["results"]:
            rows.append(
                {
                    "Date": rep["forecast_date"],
                    "Check": item["check_name"],
                    "Factor Changed": item["human_label"],
                    "Original": item["original_value"],
                    "Perturbed": item["perturbed_value"],
                    "Orig Pred": item["original_prediction"],
                    "New Pred": item["new_prediction"],
                    "Delta": item["prediction_delta"],
                    "Expected": item["expected_direction"],
                    "Observed": item["observed_direction"],
                    "Result": "PASS" if item["passed"] else "FAIL",
                    "Synthetic": item.get("is_synthetic_combination", False),
                }
            )
    if rows:
        df_rows = pd.DataFrame(rows)
        pass_cnt = int((df_rows["Result"] == "PASS").sum())
        st.metric(
            "Persisted Perturbation Suite (4 Representative Test Days)",
            f"{pass_cnt} / {len(df_rows)} checks passed",
        )
        st.dataframe(df_rows, width="stretch", hide_index=True)

shift_pct = st.slider(
    "Live Perturbation Test: Shift Previous-Week Same-Hour Demand (%)",
    min_value=-50,
    max_value=50,
    value=25,
    step=5,
)
with st.spinner("Running live perturbation check..."):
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
    orig_pred = float(ml_fc.predictions[peak_idx])
    if "lag_168h" in features_df.columns:
        orig_val = float(features_df.loc[peak_idx, "lag_168h"])
        new_val = max(1.0, orig_val * (1.0 + shift_pct / 100.0))
        mod_df = features_df.iloc[[peak_idx]].copy()
        mod_df["lag_168h"] = new_val
        new_pred = float(np.clip(ml_model.estimator.predict(mod_df)[0], 0.0, None))
        c1, c2, c3 = st.columns(3)
        c1.metric(
            f"Peak Hour ({int(ml_fc.timestamps[peak_idx].hour):02d}:00) Previous-Week Demand",
            f"{new_val:.1f}",
            delta=f"{new_val - orig_val:+.1f} ({shift_pct:+d}%)",
        )
        c2.metric("Original Prediction", f"{orig_pred:.1f}")
        c3.metric("Perturbed Prediction", f"{new_pred:.1f}", delta=f"{new_pred - orig_pred:+.1f}")

    live_rep = validate_histgbr_perturbations(ml_model, features_df, ml_fc.timestamps)
    st.dataframe(
        pd.DataFrame([r.model_dump() for r in live_rep.results])[
            [
                "check_name",
                "original_value",
                "perturbed_value",
                "original_prediction",
                "new_prediction",
                "prediction_delta",
                "passed",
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
