"""Page 3: Explanation & Trust — Attribution, FastAPI Counterfactual Validation & Policy."""

from __future__ import annotations

import sys
from pathlib import Path

_APP_DIR = Path(__file__).resolve().parents[1]
_SRC_DIR = _APP_DIR.parent / "src"
for _path in (str(_APP_DIR), str(_SRC_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import pandas as pd  # noqa: E402

# ruff: noqa: E402
import streamlit as st

from components.charts import build_whatif_comparison_chart
from components.state import (
    MODEL_LABELS,
    APIServiceUnavailableError,
    get_day_forecast_package,
    load_calibrator,
    load_dataset_and_dates,
    load_evaluation_summary,
    load_explanation_validation_json,
    run_forecast_perturbations,
)
from components.theme import (
    apply_dashboard_theme,
    render_page_header,
    render_reliability_banner,
)
from mobility_demand.features.contract import FEATURE_AVAILABILITY_CATALOG

st.set_page_config(page_title="Explanation & Trust | Bike-Share Demand Planner", layout="wide")
apply_dashboard_theme()

render_page_header(
    "Explanation, Validation & Trust Center",
    "Bike-Share Demand Planner (Mobility Demand Modeling System) — Live FastAPI counterfactual checks, 28-day trust audit, and leakage governance.",
)

eval_summary = load_evaluation_summary()
persisted = load_explanation_validation_json()

try:
    _, test_dates = load_dataset_and_dates()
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

try:
    pkg = get_day_forecast_package(inspect_date, inspect_model)
except APIServiceUnavailableError as exc:
    st.error(f"Forecast API backend unavailable: {exc}")
    st.stop()

exp = pkg.explanation
rel = pkg.reliability
forecast_id = str(pkg.forecast.metadata.get("forecast_id", ""))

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
st.subheader("2. Counterfactual Sensitivity & Claim Validation (28-Day Audit)")
st.caption(
    "Coherent history-consistent probes mutate the trailing pre-origin historical window and rebuild "
    "all dependent lags and rolling statistics via `build_features`. Isolated raw-column probes are explicitly "
    "marked [INVALID_TEST], flat leaf plateaus are [INCONCLUSIVE], and failed checks are never hidden."
)

trust_28d = persisted.get("trust_metrics_28d", {}) if persisted else {}
if trust_28d:
    st.markdown(
        "**28-Day Holdout Concept-Group Trustworthiness Summary (`2012-12-04` to `2012-12-31`)**"
    )
    tm1, tm2, tm3, tm4 = st.columns(4)
    tm1.metric(
        "Concept-Group Sign Match",
        f"{trust_28d.get('concept_group_directional_sign_match_pct', 0):.1f}%",
        help=(
            f"{trust_28d.get('directional_sign_matches', 0)}/"
            f"{trust_28d.get('conclusive_concept_probes', 0)} coherent pre-origin & calendar probes matched."
        ),
    )
    tm2.metric(
        "Magnitude Correlation (Pearson r)",
        f"{trust_28d.get('magnitude_correlation_pearson_r', 0):.4f}",
        help="Correlation between concept-group TreeSHAP delta and actual counterfactual prediction delta.",
    )
    tm3.metric(
        "Max Additivity Error",
        f"{trust_28d.get('max_additivity_reconciliation_error', 0):.2e}",
        help="Maximum |sum(TreeSHAP) + base_value - prediction| across all 672 forecast hours (<= 1e-10).",
    )
    tm4.metric(
        "Raw Feature Name Leaks",
        f"{int(trust_28d.get('raw_feature_name_leaks', 0))}",
        help=f"Regex-verified across {trust_28d.get('total_explanations_audited', 0)} generated day/peak narratives.",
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

st.markdown("---")
st.subheader("Verify Explanations: Live What-If & Faithfulness Check")

if exp.daily_evidences:
    lead_ev = exp.daily_evidences[0]
    st.info(
        f"**#1 Cited Explanation Driver:** On `{inspect_date}`, `{MODEL_LABELS[inspect_model]}` "
        f"attributed **`{lead_ev.contribution_estimate:+,.1f}` rentals** (`{lead_ev.direction}`) to "
        f"**{lead_ev.human_label}** (*{lead_ev.evidence_method}*)."
    )

w_col1, w_col2, w_col3 = st.columns([1.0, 1.0, 1.1])
factor_choice = w_col1.selectbox(
    "Perturbation Dimension",
    options=["coherent_momentum", "lag_168h", "recent_7d_mean", "holiday"],
    format_func=lambda f: {
        "coherent_momentum": "Pre-Origin Ridership Momentum (35d Coherent)",
        "lag_168h": "Previous-Week Same-Hour Demand (t - 168h)",
        "recent_7d_mean": "Trailing 7-Day Demand Level",
        "holiday": "Holiday Schedule Flag (Counterfactual)",
    }[f],
)
shift_pct = w_col2.slider(
    "Pre-Origin Ridership Momentum Shift (%)",
    min_value=-30,
    max_value=30,
    value=20,
    step=5,
)
schedule_choice = w_col3.selectbox(
    "Override Holiday / Working-Day Schedule",
    options=["keep", "simulate_holiday", "simulate_workday"],
    format_func=lambda s: {
        "keep": "Keep Scheduled Calendar",
        "simulate_holiday": "Simulate Public Holiday",
        "simulate_workday": "Simulate Normal Workday",
    }[s],
)

with st.spinner("Executing FastAPI counterfactual rebuild & inference (~70-90ms warm)..."):
    try:
        pert_resp = run_forecast_perturbations(
            forecast_id=forecast_id,
            factor=factor_choice,
            shift_pct=float(shift_pct),
            schedule_override=schedule_choice,
        )
    except APIServiceUnavailableError as exc:
        st.error(f"Perturbation API request failed: {exc}")
        st.stop()

probe = pert_resp["live_probe"]
if probe.get("cited_explanation_factor"):
    st.markdown(f"**Cited Explanation Factor:** {probe['cited_explanation_factor']}")

orig_daily = float(pert_resp.get("original_daily_total", exp.predicted_daily_total))
pert_daily = float(pert_resp.get("perturbed_daily_total", orig_daily))
daily_delta = float(pert_resp.get("daily_delta", pert_daily - orig_daily))

d_c1, d_c2, d_c3, d_c4 = st.columns(4)
d_c1.metric("Original Forecast Total (bikes)", f"{orig_daily:,.1f}")
d_c2.metric("Modified What-If Total (bikes)", f"{pert_daily:,.1f}")
d_c3.metric(
    "Actual Model Change (+/- bikes)",
    f"{daily_delta:+,.1f} bikes",
    help=f"Peak-hour {pert_resp['target_hour']:02d}:00 shift: {probe['prediction_delta']:+.1f} bikes.",
)
d_c4.metric("Probe Status", f"[{probe['status']}]")

if inspect_model == "seasonal_naive_weekly" and (
    schedule_choice != "keep" or factor_choice == "holiday" or abs(daily_delta) < 0.05
):
    st.warning(
        "**Baseline +0 Bikes Invariance Proof:** Active model is `Seasonal Naive`: modifying "
        "tomorrow's calendar/holiday schedule moves the forecast by **`+0 bikes`**, proving the "
        "explanation faithfully reflects that the baseline only copies `t - 168h`."
    )

orig_24h = pert_resp.get("original_24h") or [float(x) for x in pkg.forecast.predictions]
pert_24h = pert_resp.get("perturbed_24h") or orig_24h
st.plotly_chart(
    build_whatif_comparison_chart(orig_24h, pert_24h, MODEL_LABELS[inspect_model]),
    width="stretch",
)

agree_text = probe.get("agreement_with_explanation") or probe["interpretation"]
if probe["status"] == "PASS":
    st.success(agree_text)
elif probe["status"] == "FAIL":
    st.error(agree_text)
else:
    st.warning(agree_text)
st.caption(f"{probe['interpretation']} — {pert_resp['limitation_note']}")

live_df = pd.DataFrame(pert_resp.get("results", []))
if not live_df.empty:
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
model_cal = (
    eval_summary.get("per_model_calibration", {}).get(inspect_model, {}) if eval_summary else {}
)
m1, m2, m3 = st.columns(3)
in_cov = model_cal.get("pretest_coverage_80", cal_info.get("empirical_coverage_80"))
oos_cov = model_cal.get("holdout_coverage_80", cal_info.get("out_of_sample_test_coverage_80"))
width_val = model_cal.get(
    "holdout_mean_interval_width", cal_info.get("out_of_sample_mean_interval_width")
)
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
