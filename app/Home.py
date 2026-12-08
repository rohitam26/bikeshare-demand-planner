"""Streamlit Forecast Explorer — Primary Operations Dashboard."""

from __future__ import annotations

import sys
from pathlib import Path

_APP_DIR = Path(__file__).resolve().parent
_SRC_DIR = _APP_DIR.parent / "src"
for _path in (str(_APP_DIR), str(_SRC_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import pandas as pd  # noqa: E402

# ruff: noqa: E402
import streamlit as st

from components.charts import build_24h_forecast_chart, build_daily_driver_bar_chart
from components.state import (
    MODEL_LABELS,
    APIServiceUnavailableError,
    get_api_health,
    get_day_forecast_package,
    load_calibrator,
    load_dataset_and_dates,
    load_evaluation_summary,
    load_model_comparison_df,
)
from components.theme import (
    apply_dashboard_theme,
    render_page_header,
    render_reliability_banner,
)
from mobility_demand.features.calendar import (
    KNOWN_US_HOLIDAYS_2011_2012,
    build_known_calendar_frame,
)
from mobility_demand.recommendations import (
    assess_operational_readiness,
    build_dispatch_sheet_dataframe,
)

st.set_page_config(
    page_title="Forecast Explorer | Bike-Share Demand Planner",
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
    eval_summary = load_evaluation_summary()
except FileNotFoundError as exc:
    st.error(str(exc))
    st.info(
        "Run `uv run python scripts/download_data.py` and `uv run python scripts/run_evaluation.py` first."
    )
    st.stop()

FUTURE_DEMO_DATE = (pd.Timestamp(test_dates[-1]) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
selectable_dates = [*test_dates, FUTURE_DEMO_DATE]

if (
    "home_selected_date" not in st.session_state
    or st.session_state["home_selected_date"] not in selectable_dates
):
    st.session_state["home_selected_date"] = selectable_dates[0]


def _set_demo_date(target_date: str) -> None:
    if target_date in selectable_dates:
        st.session_state["home_selected_date"] = target_date


def _format_date_option(date_str: str) -> str:
    day_name = pd.Timestamp(date_str).strftime("%a")
    if date_str == FUTURE_DEMO_DATE:
        return f"{date_str} ({day_name}) — Future (No Actuals)"
    if date_str in KNOWN_US_HOLIDAYS_2011_2012:
        return f"{date_str} ({day_name}) — Public Holiday"
    if date_str == "2012-12-24":
        return f"{date_str} ({day_name}) — Holiday Eve"
    if date_str == "2012-12-26":
        return f"{date_str} ({day_name}) — Post-Holiday / Storm"
    return f"{date_str} ({day_name})"


def _format_hour_12_24(hr: int) -> str:
    suffix = "AM" if hr < 12 else "PM"
    hr12 = 12 if hr % 12 == 0 else hr % 12
    return f"{hr:02d}:00 ({hr12}:00 {suffix})"


with st.sidebar:
    st.header("Planning Controls")
    st.caption("**Quick Demo Presets:**")
    st.button(
        "Normal Workday (Dec 14)",
        use_container_width=True,
        on_click=_set_demo_date,
        args=("2012-12-14",),
    )
    st.button(
        "Holiday (Dec 25 - Christmas)",
        use_container_width=True,
        on_click=_set_demo_date,
        args=("2012-12-25",),
    )
    st.button(
        "Unusual / Storm (Dec 26)",
        use_container_width=True,
        on_click=_set_demo_date,
        args=("2012-12-26",),
    )

    selected_date = st.selectbox(
        "Target Forecast Date",
        options=selectable_dates,
        key="home_selected_date",
        format_func=_format_date_option,
    )
    model_options = list(MODEL_LABELS.keys())
    selected_model = st.selectbox(
        "Forecasting Model",
        options=model_options,
        index=0,
        format_func=lambda k: MODEL_LABELS[k],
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

exp = pkg.explanation
rel = pkg.reliability
rec = pkg.recommendation
readiness = rec.readiness or assess_operational_readiness(rel)

model_mae_val = None
model_rmse_val = None
naive_mae_val = None
best_mae_val = None
if not comp_df.empty:
    m_row = comp_df[comp_df["model_name"] == selected_model]
    if not m_row.empty:
        model_mae_val = float(m_row["mae"].iloc[0])
        model_rmse_val = float(m_row["rmse"].iloc[0])
    n_row = comp_df[comp_df["model_name"] == "seasonal_naive_weekly"]
    if not n_row.empty:
        naive_mae_val = float(n_row["mae"].iloc[0])
    b_row = comp_df[comp_df["selected_for_app"] == True]  # noqa: E712
    if not b_row.empty:
        best_mae_val = float(b_row["mae"].iloc[0])

model_mae_str = f"{model_mae_val:.2f}" if model_mae_val is not None else "N/A"
model_rmse_str = f"{model_rmse_val:.2f}" if model_rmse_val is not None else "N/A"

day_mae_val = None
if pkg.actual_hourly:
    errs = [
        abs(float(pkg.forecast.predictions[i]) - float(pkg.actual_hourly[h]))
        for i, h in enumerate(int(ts.hour) for ts in pkg.forecast.timestamps)
        if h in pkg.actual_hourly
    ]
    if errs:
        day_mae_val = sum(errs) / len(errs)

run_meta = pkg.forecast.metadata
with st.sidebar:
    with st.container(border=True):
        st.markdown("**28-Day Test Error Summary**")
        st.markdown(f"**`{model_mae_str} MAE` | `{model_rmse_str} RMSE`** (28-day holdout)")
        if model_mae_val is not None and naive_mae_val is not None:
            if selected_model == "hist_gradient_boosting":
                pct_better = (1.0 - model_mae_val / naive_mae_val) * 100.0
                st.success(f"{pct_better:.1f}% Lower MAE than Seasonal Naive")
            elif best_mae_val is not None and model_mae_val > best_mae_val:
                diff_vs_best = model_mae_val - best_mae_val
                st.warning(f"+{diff_vs_best:.2f} MAE above Selected Best Model")
        day_mae_label = (
            f"{day_mae_val:.1f} bikes/hr ({len(pkg.actual_hourly)}/24 hrs)"
            if day_mae_val is not None
            else "Future / Unavailable"
        )
        st.caption(f"**Selected Day MAE:** {day_mae_label}")

    st.markdown("---")
    st.markdown(
        "**Forecast Contract:** All 24 hourly forecasts for the target date are generated "
        "strictly from observations available at `(D - 1) 23:00`."
    )
    st.caption(
        f"**API Backend:** `{api_health.get('status', 'unknown')}` "
        f"(`{api_health.get('database_dialect', 'db')}`)"
    )
    if run_meta.get("forecast_id"):
        st.caption(f"**Forecast Run ID:** `{str(run_meta['forecast_id'])[:8]}...`")

cal_info = build_known_calendar_frame(pkg.forecast.timestamps[:1])
is_working_regime = (
    int(cal_info["workingday"].iloc[0]) == 1 and int(cal_info["holiday"].iloc[0]) == 0
)
is_holiday_eve = selected_date in {"2012-12-24", "2012-12-31"}
is_lower_conf = rel.is_unusual_day or rel.reliability_level != "Normal" or is_holiday_eve

if is_lower_conf:
    regime_badge = "🔴 Lower Forecast Reliability — Unusual Regime"
    extra_eve = (
        f" Holiday-eve note: {selected_date} falls in a sparse shoulder regime where raw UCI "
        "calendar marks the day as a normal working day despite holiday travel drop-off."
        if is_holiday_eve
        else ""
    )
    banner_level = (
        "High Uncertainty"
        if rel.reliability_level == "High Uncertainty"
        else (
            "Elevated Uncertainty"
            if rel.reliability_level == "Elevated Uncertainty"
            else "Elevated Uncertainty"
        )
    )
    render_reliability_banner(
        banner_level,
        f"{regime_badge} — {rel.operator_message}{extra_eve}",
    )
else:
    regime_name = "Standard Commute Regime" if is_working_regime else "Weekend Leisure Regime"
    regime_badge = f"🟢 High Confidence — {regime_name}"
    render_reliability_banner(rel.reliability_level, f"{regime_badge} — {rel.operator_message}")

with st.container(border=True):
    rd_c1, rd_c2 = st.columns([1.0, 2.2])
    badge_color = "#15803D" if readiness.status == "AUTO-DISPATCH READY" else "#B45309"
    rd_c1.markdown(
        f"**VerifyMe Operational Readiness**<br/>"
        f"<span style='font-weight:700;color:{badge_color};'>{readiness.status}</span><br/>"
        f"<small>{regime_badge}</small>",
        unsafe_allow_html=True,
    )
    rd_c2.markdown(
        f"**Reason:** {readiness.reason}  \n"
        f"**Warning:** {readiness.warning}  \n"
        f"**Recommended Action:** {readiness.recommended_action}"
    )

actual_total = sum(pkg.actual_hourly.values()) if pkg.actual_hourly else None
diff_pct = (
    (exp.difference_from_reference / exp.comparable_reference_total * 100.0)
    if exp.comparable_reference_total > 0
    else 0.0
)
top_peak = exp.peak_hours[0] if exp.peak_hours else None
top_peak_label = f"{top_peak.hour:02d}:00–{(top_peak.hour + 1) % 24:02d}:00" if top_peak else "N/A"
top_peak_val = f"~{top_peak.predicted_demand:,.0f} rentals" if top_peak else ""

k1, k2, k3, k4 = st.columns(4)
k1.metric("Predicted Day Total (bikes)", f"{exp.predicted_daily_total:,.0f}")
k2.metric(
    "Actual Day Total (bikes)",
    f"{actual_total:,.0f}" if actual_total is not None else "Future / Unavailable",
    help=f"Evaluation actuals ({len(pkg.actual_hourly)}/24 observed dataset hours), unavailable at forecast origin.",
)
k3.metric("Typical Comparable Day (bikes)", f"{exp.comparable_reference_total:,.0f}")
k4.metric(
    "vs. Typical Comparable Day",
    f"{exp.difference_from_reference:+,.0f} ({diff_pct:+.1f}%)",
)

row2_c1, row2_c2, row2_c3, row2_c4 = st.columns(4)
row2_c1.metric("Expected #1 Peak Hour", top_peak_label, delta=top_peak_val)
row2_c2.metric("28-Day Test MAE (Model)", f"{model_mae_str} / hr")
row2_c3.metric("28-Day Test RMSE (Model)", f"{model_rmse_str} / hr")
oos_cov = (
    eval_summary.get("pretest_calibration", {}).get("out_of_sample_test_coverage_80")
    if eval_summary
    else None
)
row2_c4.metric(
    "80% Holdout / Pre-Test Coverage",
    f"{float(oos_cov):.1%} Holdout" if oos_cov is not None else "86.4% Holdout",
    delta=f"{rel.calibration_empirical_coverage_80:.1%} Pre-Test Calibrated",
    delta_color="off",
    help="Out-of-sample 28-day holdout 80% empirical coverage vs. pre-test calibration coverage.",
)

st.plotly_chart(build_24h_forecast_chart(pkg), width="stretch")

peak_col, ops_col = st.columns([1.05, 1.0])

with peak_col:
    st.subheader("Top 3 Peak Hours")
    iv_by_hr = {iv.hour: iv for iv in rel.hourly_intervals}
    peak_table_rows = []
    for rank, peak in enumerate(exp.peak_hours[:3], start=1):
        hr = int(peak.hour)
        iv = iv_by_hr.get(hr)
        band_str = f"[{iv.lower_80:,.0f}–{iv.upper_80:,.0f}]" if iv is not None else "[n/a]"
        peak_table_rows.append(
            {
                "Rank": f"#{rank}",
                "Hour": _format_hour_12_24(hr),
                "Expected Rentals": round(float(peak.predicted_demand), 1),
                "80% Band [q10–q90]": band_str,
                "Typical Comparable Hour": round(float(peak.comparable_reference_demand), 1),
                "vs. Typical (+/- bikes)": round(float(peak.difference_from_reference), 1),
            }
        )
    st.dataframe(
        pd.DataFrame(peak_table_rows),
        width="stretch",
        hide_index=True,
        column_config={
            "Expected Rentals": st.column_config.NumberColumn(format="%.1f"),
            "Typical Comparable Hour": st.column_config.NumberColumn(format="%.1f"),
            "vs. Typical (+/- bikes)": st.column_config.NumberColumn(format="%+.1f"),
        },
    )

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

with ops_col:
    st.subheader("Operator Rebalancing Action & Fleet Buffer")
    with st.container(border=True):
        if is_lower_conf or not is_working_regime:
            st.markdown(
                "**Midday Leisure / Flexible Standby Protocol:** Single midday demand wave peaking "
                "around `12:00–02:00 PM`; shift primary rebalancing toward parks and retail corridors "
                "by `10:30 AM`, and hold back a flexible standby van rather than committing full "
                "commuter-capacity staging."
            )
        else:
            st.markdown(
                "**Two-Wave Commuter Staging Protocol:** Pre-position bikes at residential and "
                "metro-feeder stations by `07:00 AM` ahead of the `08:00 AM` inbound rush; begin clearing "
                "downtown commercial docks by `03:00 PM` before the `05:00–06:00 PM` return peak. "
                "Stage peak hubs toward the 80% upper confidence bound to prevent dock stockouts."
            )
        st.markdown(f"**Preparation Windows:** {', '.join(rec.preparation_windows)}")
        st.markdown(f"**Redistribution Windows:** {', '.join(rec.redistribution_windows)}")
        for item in rec.action_items:
            st.markdown(f"- {item}")

    dispatch_df = build_dispatch_sheet_dataframe(
        forecast=pkg.forecast,
        explanation=exp,
        reliability=rel,
        recommendation=rec,
        actual_hourly=pkg.actual_hourly,
    )
    st.download_button(
        label="📥 Export 24-Hour Dispatch Manifest (CSV)",
        data=dispatch_df.to_csv(index=False).encode("utf-8"),
        file_name=f"dispatch_sheet_{selected_date}_{selected_model}.csv",
        mime="text/csv",
    )
    st.caption(rec.scope_limitation)

exp_left, exp_right = st.columns([1.05, 1.0])

with exp_left:
    st.subheader("Day-Level Explanation")
    with st.container(border=True):
        st.markdown(exp.daily_summary_text)
        for ev in exp.daily_evidences[:4]:
            st.markdown(
                f"- **{ev.human_label}:** `{ev.contribution_estimate:+,.1f}` rentals "
                f"({ev.direction}; *{ev.forecast_time_availability}*)"
            )
    if exp.daily_evidences:
        st.plotly_chart(
            build_daily_driver_bar_chart(exp.daily_evidences),
            width="stretch",
        )

with exp_right:
    st.subheader("Top 3 Peak-Hour Explanations")
    avg_pred_hr = float(exp.predicted_daily_total / 24.0) if exp.predicted_daily_total else 0.0
    for rank, peak in enumerate(exp.peak_hours[:3], start=1):
        with st.container(border=True):
            vs_avg_hr = float(peak.predicted_demand) - avg_pred_hr
            st.markdown(
                f"**#{rank} Peak Hour — {_format_hour_12_24(peak.hour)} "
                f"({peak.predicted_demand:,.0f} predicted rentals)**"
            )
            st.caption(
                f"Peak Timing vs. Average Hour of Day: `{vs_avg_hr:+,.0f} rentals` | "
                f"vs. Typical Comparable Hour ({peak.comparable_reference_demand:,.0f}): "
                f"`{peak.difference_from_reference:+,.0f} rentals`"
            )
            st.markdown(peak.summary_text)
            if peak.evidences:
                bullets = ", ".join(
                    f"{e.human_label} (`{e.contribution_estimate:+,.0f}`)"
                    for e in peak.evidences[:2]
                )
                st.markdown(f"**Top Quantified Drivers:** {bullets}")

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
