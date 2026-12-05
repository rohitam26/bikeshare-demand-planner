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
from components.theme import (
    apply_dashboard_theme,
    render_page_header,
    render_reliability_banner,
)
from mobility_demand.config import DEFAULT_CONFIG
from mobility_demand.explainability import validate_histgbr_perturbations
from mobility_demand.features.builder import build_features
from mobility_demand.features.contract import FEATURE_AVAILABILITY_CATALOG
from mobility_demand.forecasting.prediction_service import build_tuned_histgbr_from_summary
from mobility_demand.forecasting.splits import get_forecast_origin

st.set_page_config(page_title="Explanation & Trust | Mobility Demand", layout="wide")
apply_dashboard_theme()

render_page_header(
    "Explanation, Validation & Trust Center",
    "Clearly separates statistical model attribution, counterfactual sensitivity testing, empirical uncertainty, and non-causal operational scope.",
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

st.subheader(f"1. Model Attribution vs. Historical Benchmark — {MODEL_LABELS[inspect_model]}")
c_attr, c_hist = st.columns(2)
with c_attr:
    with st.container(border=True):
        st.markdown("**Model Attribution (Statistical, Non-Causal)**")
        st.markdown(
            f"Explains how `{exp.selected_model}` shifted its prediction from its internal "
            "training/reference baseline. Measures feature weighting, not real-world causality."
        )
with c_hist:
    with st.container(border=True):
        st.markdown("**Historical Comparison (56d Operational Benchmark)**")
        st.markdown(
            f"Predicted daily total (`{exp.predicted_daily_total:,.0f}`) vs. comparable pre-origin "
            f"day-type mean (`{exp.comparable_reference_total:,.0f}`, delta `{exp.difference_from_reference:+,.0f}`)."
        )

with st.container(border=True):
    st.markdown(exp.daily_summary_text)

# Full-width evidence tables avoid horizontal clipping on laptop and tablet screens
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
        column_config={
            "human_label": "Driver Group",
            "direction": "Direction",
            "contribution_estimate": st.column_config.NumberColumn("Daily Delta", format="%+.1f"),
            "reference_value": st.column_config.NumberColumn("Ref Value", format="%.1f"),
            "evidence_method": "Attribution Method",
        },
    )

st.markdown("**Top-3 Peak-Hour Driver Evidence**")
peak_ev_rows = []
for peak in exp.peak_hours:
    for ev in peak.evidences[:2]:
        peak_ev_rows.append(
            {
                "Hour": f"{peak.hour:02d}:00",
                "Predicted": peak.predicted_demand,
                "Driver Group": ev.human_label,
                "Direction": ev.direction,
                "Hourly Delta": ev.contribution_estimate,
                "Method": ev.evidence_method,
            }
        )
if peak_ev_rows:
    st.dataframe(
        pd.DataFrame(peak_ev_rows),
        width="stretch",
        hide_index=True,
        column_config={
            "Predicted": st.column_config.NumberColumn(format="%.1f"),
            "Hourly Delta": st.column_config.NumberColumn(format="%+.1f"),
        },
    )

st.caption(exp.non_causal_disclaimer)

st.markdown("---")
st.subheader("2. Counterfactual Sensitivity & Claim Validation")
st.caption(
    "History-consistent probes mutate pre-origin demand and rebuild all dependent lags and rolling "
    "statistics via `build_features`. Isolated raw-column probes are explicitly marked [INVALID_TEST], "
    "tree-leaf plateaus with 0.0 shift are [INCONCLUSIVE], and failed/inconclusive checks are never hidden."
)

if persisted and "reports" in persisted:
    rows = []
    for rep in persisted["reports"]:
        for item in rep["results"]:
            raw_status = item.get("status", "PASS" if item["passed"] else "FAIL")
            rows.append(
                {
                    "Date": rep["forecast_date"],
                    "Timestamp": item.get("target_timestamp", ""),
                    "Check": item["check_name"],
                    "Mode": item.get("perturbation_mode", ""),
                    "Orig Val": item["original_value"],
                    "Pert Val": item["perturbed_value"],
                    "Delta": item["prediction_delta"],
                    "SHAP": item.get("original_shap_contribution", 0.0),
                    "Expected": item["expected_direction"],
                    "Observed": item["observed_direction"],
                    "Status": f"[{raw_status}]",
                    "_raw_status": raw_status,
                }
            )
    if rows:
        df_rows = pd.DataFrame(rows)
        s_counts = df_rows["_raw_status"].value_counts().to_dict()
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("PASS (Valid)", int(s_counts.get("PASS", 0)))
        k2.metric("FAIL (Contradicted)", int(s_counts.get("FAIL", 0)))
        k3.metric("INCONCLUSIVE (Plateau)", int(s_counts.get("INCONCLUSIVE", 0)))
        k4.metric("INVALID_TEST (Raw Probe)", int(s_counts.get("INVALID_TEST", 0)))
        st.dataframe(
            df_rows.drop(columns=["_raw_status"]),
            width="stretch",
            hide_index=True,
            column_config={
                "Orig Val": st.column_config.NumberColumn(format="%.1f"),
                "Pert Val": st.column_config.NumberColumn(format="%.1f"),
                "Delta": st.column_config.NumberColumn(format="%+.1f"),
                "SHAP": st.column_config.NumberColumn(format="%+.1f"),
            },
        )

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
            f"Peak Hour ({peak_ts.hour:02d}:00) Prior-Week Demand",
            f"{new_val:.1f}",
            delta=f"{new_val - orig_val:+.1f} ({shift_pct:+d}%)",
        )
        c2.metric("Original Prediction", f"{orig_pred:.1f}")
        c3.metric("Perturbed Prediction", f"{new_pred:.1f}", delta=f"{new_pred - orig_pred:+.1f}")

    live_rep = validate_histgbr_perturbations(
        ml_model, features_df, ml_fc.timestamps, history=history
    )
    live_df = pd.DataFrame([r.model_dump() for r in live_rep.results])
    live_df["status_label"] = live_df["status"].map(lambda s: f"[{s}]")
    st.dataframe(
        live_df[
            [
                "check_name",
                "perturbation_mode",
                "original_value",
                "perturbed_value",
                "prediction_delta",
                "original_shap_contribution",
                "status_label",
                "interpretation",
            ]
        ],
        width="stretch",
        hide_index=True,
        column_config={
            "check_name": "Check",
            "perturbation_mode": "Mode",
            "original_value": st.column_config.NumberColumn("Orig Val", format="%.1f"),
            "perturbed_value": st.column_config.NumberColumn("Pert Val", format="%.1f"),
            "prediction_delta": st.column_config.NumberColumn("Delta", format="%+.1f"),
            "original_shap_contribution": st.column_config.NumberColumn("SHAP", format="%+.1f"),
            "status_label": "Outcome",
            "interpretation": "Details",
        },
    )

st.markdown("---")
st.subheader("3. Empirical Uncertainty & Forecast-Time Governance")
cal_info = eval_summary.get("pretest_calibration", {}) if eval_summary else {}
m1, m2, m3 = st.columns(3)
in_cov = cal_info.get("empirical_coverage_80")
oos_cov = cal_info.get("out_of_sample_test_coverage_80")
width_val = cal_info.get("out_of_sample_mean_interval_width")
m1.metric("Pre-Test 80% Calibration", f"{in_cov:.1%}" if in_cov else "N/A")
m2.metric("Holdout 28d 80% Coverage", f"{oos_cov:.1%}" if oos_cov else "N/A")
m3.metric("Mean 80% Interval Width", f"{width_val:.1f} / hr" if width_val else "N/A")

render_reliability_banner(
    rel.reliability_level,
    f"{rel.operator_message} (Empirical prediction intervals express historical spread, not a coverage guarantee.)",
)

col_l, col_r = st.columns(2)
with col_l:
    with st.container(border=True):
        st.markdown("**Leakage Boundaries & Operational Limitations**")
        st.markdown(
            "- **Single Origin:** `(D - 1) 23:00:00` for all 24 hours of day `D`.\n"
            "- **Excluded Target Fields:** Target-day weather (`temp`, `atemp`, `hum`, `windspeed`, `weathersit`) "
            "and target counts (`casual`, `registered`, `cnt`) never enter features.\n"
            "- **Known Limits:** Unpredicted storms, sparse public holidays (`21` in dataset), non-causal attributions, "
            "and city-wide aggregate demand only (no station-level dock counts)."
        )
with col_r:
    avail_rows = [
        {"Feature / Column": k, "Forecast-Time Availability": v.value}
        for k, v in FEATURE_AVAILABILITY_CATALOG.items()
    ]
    st.dataframe(pd.DataFrame(avail_rows), width="stretch", height=240, hide_index=True)
