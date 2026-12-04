"""Streamlit Forecast Explorer — Primary Operations Dashboard."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from components.charts import build_24h_forecast_chart
from components.state import (
    MODEL_LABELS,
    get_day_forecast_package,
    load_dataset_and_dates,
    load_evaluation_summary,
    load_model_comparison_df,
)
from mobility_demand.features.calendar import KNOWN_US_HOLIDAYS_2011_2012
from mobility_demand.forecasting.prediction_service import compute_peak_table_rows

st.set_page_config(
    page_title="Mobility Demand Modeling System",
    page_icon="🚲",
    layout="wide",
)

st.title("Mobility Demand Modeling System")
st.caption(
    "Explainable 24-hour-ahead bike-share demand planning | "
    "Single forecast origin prior to target day | No target-day weather leakage"
)

try:
    full_df, test_dates = load_dataset_and_dates()
    comp_df = load_model_comparison_df()
    eval_summary = load_evaluation_summary()
except FileNotFoundError as exc:
    st.error(str(exc))
    st.info(
        "Run `uv run python scripts/download_data.py` and `uv run python scripts/run_evaluation.py` first."
    )
    st.stop()


def _format_date_option(date_str: str) -> str:
    day_name = pd.Timestamp(date_str).strftime("%a")
    tag = " — Public Holiday" if date_str in KNOWN_US_HOLIDAYS_2011_2012 else ""
    return f"{date_str} ({day_name}){tag}"


with st.sidebar:
    st.header("Planning Controls")
    selected_date = st.selectbox(
        "Target Forecast Date (28-Day Test Window)",
        options=test_dates,
        index=0,
        format_func=_format_date_option,
    )
    model_options = list(MODEL_LABELS.keys())
    selected_model = st.selectbox(
        "Forecasting Model",
        options=model_options,
        index=0,
        format_func=lambda k: MODEL_LABELS[k],
    )
    st.markdown("---")
    st.markdown(
        "**Forecast Contract:** Every hourly prediction for the selected date is computed "
        "strictly from information available at `23:00` on the preceding evening."
    )

with st.spinner("Generating forecast and model-faithful explanations..."):
    pkg = get_day_forecast_package(selected_date, selected_model)

exp = pkg.explanation
rel = pkg.reliability
rec = pkg.recommendation

# Top reliability signal banner
if rel.reliability_level == "High Uncertainty":
    st.warning(f"**{rel.reliability_level}** — {rel.operator_message}")
elif rel.reliability_level == "Elevated Uncertainty":
    st.info(f"**{rel.reliability_level}** — {rel.operator_message}")
else:
    st.success(f"**{rel.reliability_level}** — {rel.operator_message}")

# Model test-period error summary row
model_mae_str = "N/A"
model_rmse_str = "N/A"
if not comp_df.empty:
    m_row = comp_df[comp_df["model_name"] == selected_model]
    if not m_row.empty:
        model_mae_str = f"{float(m_row['mae'].iloc[0]):.2f}"
        model_rmse_str = f"{float(m_row['rmse'].iloc[0]):.2f}"

actual_total = sum(pkg.actual_hourly.values()) if pkg.actual_hourly else None

col1, col2, col3, col4, col5 = st.columns(5)
col1.metric(
    "Predicted Daily Rentals",
    f"{exp.predicted_daily_total:,.0f}",
    delta=f"{exp.difference_from_reference:+,.0f} vs. typical day",
)
col2.metric(
    "Typical Comparable Day",
    f"{exp.comparable_reference_total:,.0f}",
)
col3.metric(
    "Observed Actual Total (Eval)",
    f"{actual_total:,.0f}" if actual_total is not None else "Future / Unavailable",
    help=f"{len(pkg.actual_hourly)}/24 observed hours recorded in dataset for evaluation.",
)
col4.metric(
    "28-Day Test MAE (Selected)",
    f"{model_mae_str} / hr",
)
col5.metric(
    "28-Day Test RMSE (Selected)",
    f"{model_rmse_str} / hr",
)

# 24-hour forecast chart
st.plotly_chart(build_24h_forecast_chart(pkg), width="stretch")

# Explanations + Peak Hours Table
left_col, right_col = st.columns([1.25, 1.0])

with left_col:
    st.subheader("Daily Demand Explanation")
    st.write(exp.daily_summary_text)

    st.subheader("Top 3 Peak-Hour Explanations")
    for rank, peak in enumerate(exp.peak_hours, start=1):
        st.markdown(f"**#{rank} — {peak.summary_text}**")

with right_col:
    st.subheader("Top 3 Predicted Peak Hours")
    comparable_ref_map = {p.hour: p.comparable_reference_demand for p in exp.peak_hours}
    peak_rows = compute_peak_table_rows(
        pkg.forecast.predictions,
        pkg.forecast.timestamps,
        comparable_ref=comparable_ref_map,
    )
    st.dataframe(pd.DataFrame(peak_rows), width="stretch", hide_index=True)

    st.subheader("Operational Recommendations")
    st.markdown(f"**Preparation Windows:** {', '.join(rec.preparation_windows)}")
    st.markdown(f"**Redistribution Windows:** {', '.join(rec.redistribution_windows)}")
    for item in rec.action_items:
        st.markdown(f"- {item}")
    st.caption(rec.scope_limitation)

with st.expander("Engineering & Attribution Details (Technical View)"):
    st.write(
        f"**Selected Model:** `{exp.selected_model}` ({exp.model_type}) | "
        f"**Forecast Origin:** `{exp.forecast_origin}` | "
        f"**Pre-test 80% Interval Calibration Coverage:** `{rel.calibration_empirical_coverage_80:.1%}`"
    )
    if exp.reconciliation_abs_error is not None:
        st.write(
            f"**Additive Explanation Reconciliation Error:** `{exp.reconciliation_abs_error:.6f}`"
        )
    st.caption(exp.non_causal_disclaimer)
    ev_df = pd.DataFrame([e.model_dump() for e in exp.daily_evidences])
    if not ev_df.empty:
        st.dataframe(
            ev_df[
                [
                    "human_label",
                    "direction",
                    "contribution_estimate",
                    "evidence_method",
                    "forecast_time_availability",
                ]
            ],
            width="stretch",
            hide_index=True,
        )
