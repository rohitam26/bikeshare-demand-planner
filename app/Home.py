"""Streamlit Forecast Explorer — Primary Operations Dashboard."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from components.charts import build_24h_forecast_chart
from components.state import (
    MODEL_LABELS,
    APIServiceUnavailableError,
    get_api_health,
    get_day_forecast_package,
    load_calibrator,
    load_dataset_and_dates,
    load_model_comparison_df,
)
from components.theme import (
    apply_dashboard_theme,
    render_page_header,
    render_reliability_banner,
)
from mobility_demand.features.calendar import KNOWN_US_HOLIDAYS_2011_2012
from mobility_demand.forecasting.prediction_service import compute_peak_table_rows
from mobility_demand.recommendations import (
    assess_operational_readiness,
    build_dispatch_sheet_dataframe,
)

st.set_page_config(
    page_title="Forecast Explorer | Mobility Demand",
    page_icon="🚲",
    layout="wide",
)
apply_dashboard_theme()

render_page_header(
    "Forecast Explorer",
    "Explainable 24-hour-ahead bike-share demand planning | Single (D - 1) 23:00 forecast origin | Zero target-day weather leakage",
)

try:
    full_df, test_dates = load_dataset_and_dates()
    load_calibrator()
    comp_df = load_model_comparison_df()
except FileNotFoundError as exc:
    st.error(str(exc))
    st.info(
        "Run `uv run python scripts/download_data.py` and `uv run python scripts/run_evaluation.py` first."
    )
    st.stop()

FUTURE_DEMO_DATE = (pd.Timestamp(test_dates[-1]) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
selectable_dates = [*test_dates, FUTURE_DEMO_DATE]


def _format_date_option(date_str: str) -> str:
    day_name = pd.Timestamp(date_str).strftime("%a")
    if date_str == FUTURE_DEMO_DATE:
        return f"{date_str} ({day_name}) — Future (No Actuals)"
    if date_str in KNOWN_US_HOLIDAYS_2011_2012:
        return f"{date_str} ({day_name}) — Public Holiday"
    return f"{date_str} ({day_name})"


with st.sidebar:
    st.header("Planning Controls")
    selected_date = st.selectbox(
        "Target Forecast Date",
        options=selectable_dates,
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
        "**Forecast Contract:** All 24 hourly forecasts for the target date are generated "
        "strictly from observations available at `23:00` on the preceding evening."
    )

with st.spinner("Generating forecast and model-faithful explanations via FastAPI..."):
    try:
        pkg = get_day_forecast_package(selected_date, selected_model)
        api_health = get_api_health()
    except APIServiceUnavailableError as exc:
        st.error(f"Forecast API backend unavailable: {exc}")
        st.info(
            "Start the FastAPI backend with `uv run python scripts/run_api.py` or unset `MOBILITY_API_BASE_URL` for in-process mode."
        )
        st.stop()

run_meta = pkg.forecast.metadata
with st.sidebar:
    st.caption(
        f"**API Backend:** `{api_health.get('status', 'unknown')}` "
        f"(`{api_health.get('database_dialect', 'db')}`)"
    )
    if run_meta.get("forecast_id"):
        st.caption(f"**Forecast Run ID:** `{str(run_meta['forecast_id'])[:8]}...`")

exp = pkg.explanation
rel = pkg.reliability
rec = pkg.recommendation
readiness = rec.readiness or assess_operational_readiness(rel)

render_reliability_banner(rel.reliability_level, rel.operator_message)

with st.container(border=True):
    rd_c1, rd_c2 = st.columns([1.0, 2.2])
    badge_color = "#15803D" if readiness.status == "AUTO-DISPATCH READY" else "#B45309"
    rd_c1.markdown(
        f"**VerifyMe Operational Readiness**<br/>"
        f"<span style='font-weight:700;color:{badge_color};'>{readiness.status}</span>",
        unsafe_allow_html=True,
    )
    rd_c2.markdown(
        f"**Reason:** {readiness.reason}  \n"
        f"**Warning:** {readiness.warning}  \n"
        f"**Recommended Action:** {readiness.recommended_action}"
    )

model_mae_str = "N/A"
model_rmse_str = "N/A"
if not comp_df.empty:
    m_row = comp_df[comp_df["model_name"] == selected_model]
    if not m_row.empty:
        model_mae_str = f"{float(m_row['mae'].iloc[0]):.2f}"
        model_rmse_str = f"{float(m_row['rmse'].iloc[0]):.2f}"

actual_total = sum(pkg.actual_hourly.values()) if pkg.actual_hourly else None
top_peak = exp.peak_hours[0] if exp.peak_hours else None
top_peak_label = f"{top_peak.hour:02d}:00–{(top_peak.hour + 1) % 24:02d}:00" if top_peak else "N/A"
top_peak_val = f"~{top_peak.predicted_demand:,.0f} rentals" if top_peak else ""

# Responsive 3 + 2 metric rows prevent truncation across desktop, tablet, and narrow mobile widths
row1_c1, row1_c2, row1_c3 = st.columns(3)
row1_c1.metric(
    "Predicted Daily Rentals",
    f"{exp.predicted_daily_total:,.0f}",
    delta=f"{exp.difference_from_reference:+,.0f} vs. typical ({exp.comparable_reference_total:,.0f})",
)
row1_c2.metric(
    "Expected Peak Hour",
    top_peak_label,
    delta=top_peak_val,
)
row1_c3.metric(
    "Observed Actual Total",
    f"{actual_total:,.0f}" if actual_total is not None else "Future / Unavailable",
    help=f"Evaluation actuals ({len(pkg.actual_hourly)}/24 observed dataset hours), unavailable at forecast origin.",
)

row2_c1, row2_c2, row2_c3 = st.columns(3)
row2_c1.metric("Holdout Test MAE (Model)", f"{model_mae_str} / hr")
row2_c2.metric("Holdout Test RMSE (Model)", f"{model_rmse_str} / hr")
row2_c3.metric(
    "80% Pre-Test Coverage",
    f"{rel.calibration_empirical_coverage_80:.1%}",
    help="In-calibration pre-test 80% empirical coverage; out-of-sample 28d test coverage is 86.4%.",
)

st.plotly_chart(build_24h_forecast_chart(pkg), width="stretch")

left_col, right_col = st.columns([1.15, 1.0])

with left_col:
    st.subheader("Daily Demand Explanation")
    with st.container(border=True):
        st.markdown(exp.daily_summary_text)

    st.subheader("Top 3 Peak-Hour Explanations")
    for rank, peak in enumerate(exp.peak_hours, start=1):
        with st.container(border=True):
            st.markdown(
                f"**Peak #{rank} — {peak.hour:02d}:00–{(peak.hour + 1) % 24:02d}:00 "
                f"({peak.predicted_demand:,.0f} predicted rentals)**"
            )
            st.markdown(peak.summary_text)

with right_col:
    st.subheader("Top 3 Predicted Peak Hours")
    comparable_ref_map = {p.hour: p.comparable_reference_demand for p in exp.peak_hours}
    peak_rows = compute_peak_table_rows(
        pkg.forecast.predictions,
        pkg.forecast.timestamps,
        comparable_ref=comparable_ref_map,
    )
    st.dataframe(
        pd.DataFrame(peak_rows),
        width="stretch",
        hide_index=True,
        column_config={
            "Rank": st.column_config.NumberColumn("Rank", format="%d"),
            "Predicted Rentals": st.column_config.NumberColumn("Predicted", format="%.1f"),
            "Comparable Reference": st.column_config.NumberColumn("Typical Ref", format="%.1f"),
            "Delta vs. Reference": st.column_config.NumberColumn("Delta", format="%+.1f"),
        },
    )

    st.subheader("Operational Recommendations & Peak Buffer Heuristic")
    with st.container(border=True):
        st.markdown(f"**Preparation Windows:** {', '.join(rec.preparation_windows)}")
        st.markdown(f"**Redistribution Windows:** {', '.join(rec.redistribution_windows)}")
        for item in rec.action_items:
            st.markdown(f"- {item}")

    if rec.peak_buffers:
        buf_df = pd.DataFrame(
            [
                {
                    "Rank": pb.rank,
                    "Peak Window": pb.hour_window,
                    "Expected": pb.expected_rentals,
                    "q10": pb.q10_lower,
                    "q90": pb.q90_upper,
                    "Upper Buffer": pb.upper_buffer,
                    "Preparation Note": pb.suggested_preparation,
                }
                for pb in rec.peak_buffers
            ]
        )
        st.dataframe(
            buf_df,
            width="stretch",
            hide_index=True,
            column_config={
                "Rank": st.column_config.NumberColumn(format="%d"),
                "Expected": st.column_config.NumberColumn(format="%.1f"),
                "q10": st.column_config.NumberColumn(format="%.1f"),
                "q90": st.column_config.NumberColumn(format="%.1f"),
                "Upper Buffer": st.column_config.NumberColumn("+Tail", format="+%.1f"),
            },
        )
        st.caption(rec.buffer_heuristic_disclaimer)

    dispatch_df = build_dispatch_sheet_dataframe(
        forecast=pkg.forecast,
        explanation=exp,
        reliability=rel,
        recommendation=rec,
        actual_hourly=pkg.actual_hourly,
    )
    st.download_button(
        label="Download 24h Dispatch Sheet (CSV)",
        data=dispatch_df.to_csv(index=False).encode("utf-8"),
        file_name=f"dispatch_sheet_{selected_date}_{selected_model}.csv",
        mime="text/csv",
    )
    st.caption(rec.scope_limitation)

with st.expander("Engineering & Attribution Details (Technical View)"):
    st.write(
        f"**Selected Model:** `{exp.selected_model}` ({exp.model_type}) | "
        f"**Forecast Origin:** `{exp.forecast_origin}` | "
        f"**Pre-test 80% Calibration Coverage:** `{rel.calibration_empirical_coverage_80:.1%}`"
    )
    if run_meta.get("forecast_id"):
        st.write(
            f"**Persisted Run ID:** `{run_meta['forecast_id']}` | "
            f"**Idempotency Key:** `{run_meta.get('idempotency_key', 'n/a')}` | "
            f"**Deduplicated Hit:** `{run_meta.get('deduplicated', False)}`"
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
            column_config={
                "human_label": "Driver Group",
                "direction": "Direction",
                "contribution_estimate": st.column_config.NumberColumn(
                    "Contribution", format="%+.1f"
                ),
                "evidence_method": "Method",
                "forecast_time_availability": "Availability",
            },
        )
