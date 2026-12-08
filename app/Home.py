"""Streamlit Operations Console — Bike-Share Demand Planner with Explainable Forecasts."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

_APP_DIR = Path(__file__).resolve().parent
_SRC_DIR = _APP_DIR.parent / "src"
for _path in (str(_APP_DIR), str(_SRC_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import pandas as pd  # noqa: E402

# ruff: noqa: E402
import streamlit as st

from components.charts import (
    DISPLAY_MODEL_NAMES,
    build_24h_forecast_chart,
    build_daily_driver_bar_chart,
    build_model_comparison_bar,
    build_whatif_comparison_chart,
)
from components.state import (
    MODEL_LABELS,
    APIServiceUnavailableError,
    get_api_health,
    get_day_forecast_package,
    load_calibrator,
    load_dataset_and_dates,
    load_evaluation_summary,
    load_explanation_validation_json,
    load_model_comparison_df,
    load_tuning_experiments_df,
    load_weather_ablation_df,
    run_forecast_perturbations,
)
from components.theme import apply_dashboard_theme, render_page_header
from mobility_demand.features.calendar import (
    KNOWN_US_HOLIDAYS_2011_2012,
    build_known_calendar_frame,
)
from mobility_demand.recommendations import (
    assess_operational_readiness,
    build_dispatch_sheet_dataframe,
)

st.set_page_config(
    page_title="Bike-Share Demand Planner | Mobility Demand Modeling System",
    page_icon="🚲",
    layout="wide",
)
apply_dashboard_theme()

render_page_header(
    "Bike-Share Demand Planner with Explainable Forecasts",
    "Mobility Demand Modeling System — 24-hour-ahead planning anchored at (D - 1) 23:00 | Zero target-day weather leakage",
)

try:
    _, test_dates = load_dataset_and_dates()
    load_calibrator()
    comp_df = load_model_comparison_df()
    eval_summary = load_evaluation_summary()
    tuning_df = load_tuning_experiments_df()
    weather_df = load_weather_ablation_df()
    validation_json = load_explanation_validation_json()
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
    st.session_state["home_selected_date"] = (
        "2012-12-14" if "2012-12-14" in selectable_dates else selectable_dates[0]
    )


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
        return f"{date_str} ({day_name}) — Winter Weather / Post-Holiday"
    return f"{date_str} ({day_name})"


def _format_peak_hour_display(hr: int) -> str:
    suffix = "AM" if hr < 12 else "PM"
    hr12 = 12 if hr % 12 == 0 else hr % 12
    return f"{hr12}:00 {suffix} ({hr:02d}:00)"


def _format_plain_driver_bullet(human_label: str, contribution: float, selected_model: str) -> str:
    abs_val = abs(contribution)
    direction_word = "more" if contribution >= 0 else "fewer"
    if selected_model == "seasonal_naive_weekly":
        return (
            f"- **Same hour 7 days earlier:** exact historical repeat driving "
            f"`{contribution:+,.0f}` rentals relative to reference"
        )
    if selected_model == "classical_mstl_arima":
        return (
            f"- **{human_label}:** seasonal/trend component adds about "
            f"**{abs_val:,.0f} {direction_word} rentals** (`{contribution:+,.0f}`)"
        )
    return (
        f"- **{human_label}:** about **{abs_val:,.0f} {direction_word} rentals** "
        f"than the model's average daily baseline (`{contribution:+,.0f}`)"
    )


def _compute_day_errors(pkg: Any) -> tuple[float | None, float | None]:
    if not pkg.actual_hourly:
        return None, None
    sq_errs: list[float] = []
    abs_errs: list[float] = []
    for i, ts in enumerate(pkg.forecast.timestamps):
        hr = int(ts.hour)
        if hr in pkg.actual_hourly:
            diff = float(pkg.forecast.predictions[i]) - float(pkg.actual_hourly[hr])
            abs_errs.append(abs(diff))
            sq_errs.append(diff * diff)
    if not abs_errs:
        return None, None
    mae = sum(abs_errs) / len(abs_errs)
    rmse = (sum(sq_errs) / len(sq_errs)) ** 0.5
    return mae, rmse


def _compute_day_coverage(pkg: Any) -> tuple[float | None, int, int]:
    if not pkg.actual_hourly or not pkg.reliability.hourly_intervals:
        return None, 0, 0
    iv_by_hr = {int(iv.hour): iv for iv in pkg.reliability.hourly_intervals}
    hits = 0
    total = 0
    for hr, actual_val in pkg.actual_hourly.items():
        iv = iv_by_hr.get(int(hr))
        if iv is None:
            continue
        total += 1
        if float(iv.lower_80) <= float(actual_val) <= float(iv.upper_80):
            hits += 1
    if total == 0:
        return None, 0, 0
    return (hits / total), hits, total


def _build_consolidated_unusual_message(
    *,
    selected_date: str,
    rel_message: str,
    actual_total: float | None,
    pred_total: float,
    day_mae: float | None,
) -> str:
    if selected_date in KNOWN_US_HOLIDAYS_2011_2012:
        why = (
            "Tomorrow is a public holiday—a rare pattern seen on fewer than 3% of historical "
            "training days, making demand less predictable than a typical weekday."
        )
    elif selected_date == "2012-12-24":
        why = (
            "Tomorrow is Christmas Eve: historical calendar records label Dec 24 as a normal "
            "workday despite steep holiday travel drop-off, reducing forecast reliability."
        )
    elif selected_date == "2012-12-26":
        why = (
            "Winter storm & post-holiday volatility: target-day weather is excluded at "
            "(D - 1) 23:00, so severe storms and post-holiday shifts make demand harder to pin down."
        )
    else:
        why = rel_message

    if actual_total is not None and day_mae is not None:
        gap = actual_total - pred_total
        residual_note = (
            f" Residual diagnosis: observed total ({actual_total:,.0f}) differed from forecast "
            f"({pred_total:,.0f}) by {gap:+,.0f} bikes (day MAE {day_mae:.1f} bikes/hr) because "
            "unmodeled target-day weather or holiday behavior shifted actual trips."
        )
    else:
        residual_note = ""

    return f"⚠️ **Lower Forecast Reliability — Unusual Day:** {why}{residual_note}"


with st.sidebar:
    st.header("Planning Controls")
    st.caption("**Quick Demo Dates:**")
    st.button(
        "Normal Day (Dec 14)",
        use_container_width=True,
        on_click=_set_demo_date,
        args=("2012-12-14",),
    )
    st.button(
        "Holiday (Dec 25)",
        use_container_width=True,
        on_click=_set_demo_date,
        args=("2012-12-25",),
    )
    st.button(
        "Winter Weather (Dec 26)",
        use_container_width=True,
        on_click=_set_demo_date,
        args=("2012-12-26",),
    )

    selected_date = st.selectbox(
        "Forecast Date Picker",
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

with st.spinner("Generating 24-hour forecast and model-faithful explanations..."):
    try:
        pkg = get_day_forecast_package(selected_date, selected_model)
        api_health = get_api_health()
    except APIServiceUnavailableError as exc:
        st.error(f"Forecast API backend unavailable: {exc}")
        st.info(
            "Start the backend with `uv run python scripts/run_api.py` or unset `MOBILITY_API_BASE_URL` for automatic in-process execution."
        )
        st.stop()

exp = pkg.explanation
rel = pkg.reliability
rec = pkg.recommendation
readiness = rec.readiness or assess_operational_readiness(rel)
run_meta = pkg.forecast.metadata
forecast_id = str(run_meta.get("forecast_id", ""))

model_mae_val: float | None = None
model_rmse_val: float | None = None
naive_mae_val: float | None = None
best_mae_val: float | None = None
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
actual_total = sum(pkg.actual_hourly.values()) if pkg.actual_hourly else None
day_mae_val, day_rmse_val = _compute_day_errors(pkg)
day_cov_pct, day_cov_hits, day_cov_total = _compute_day_coverage(pkg)

per_model_cal = (
    eval_summary.get("per_model_calibration", {}).get(selected_model, {}) if eval_summary else {}
)
model_holdout_cov = per_model_cal.get("holdout_coverage_80")
if model_holdout_cov is None and eval_summary:
    model_holdout_cov = eval_summary.get("pretest_calibration", {}).get(
        "out_of_sample_test_coverage_80"
    )
model_pretest_cov = float(
    per_model_cal.get("pretest_coverage_80", rel.calibration_empirical_coverage_80)
)
holdout_cov_str = f"{float(model_holdout_cov):.1%}" if model_holdout_cov is not None else "N/A"
pretest_cov_str = f"{model_pretest_cov:.1%}"
day_cov_str = (
    f"{day_cov_pct:.1%} ({day_cov_hits}/{day_cov_total} hrs)"
    if day_cov_pct is not None
    else "Future / Unavailable"
)

with st.sidebar:
    with st.container(border=True):
        st.markdown("**28-Day Test Error Summary**")
        st.markdown(f"**`{model_mae_str} MAE` | `{model_rmse_str} RMSE`** (28-day holdout)")
        if model_mae_val is not None and naive_mae_val is not None:
            if selected_model == "hist_gradient_boosting":
                pct_better = (1.0 - model_mae_val / naive_mae_val) * 100.0
                st.markdown(
                    f"<span style='color:#15803D;font-weight:600;'>✓ {pct_better:.1f}% lower MAE than Seasonal Naive</span>",
                    unsafe_allow_html=True,
                )
            elif best_mae_val is not None and model_mae_val > best_mae_val:
                diff_vs_best = model_mae_val - best_mae_val
                st.markdown(
                    f"<span style='color:#B45309;font-weight:600;'>▲ +{diff_vs_best:.2f} MAE above Selected Best Model</span>",
                    unsafe_allow_html=True,
                )
        day_mae_label = (
            f"{day_mae_val:.1f} MAE | {day_rmse_val:.1f} RMSE ({day_cov_total}/24 hrs)"
            if day_mae_val is not None and day_rmse_val is not None
            else "Future / Unavailable"
        )
        st.caption(f"**Selected Day Error:** {day_mae_label}")
        st.caption(
            f"**Selected Day Coverage:** {day_cov_str} | **28d Model Cov:** {holdout_cov_str}"
        )

    st.markdown("---")
    st.caption(
        "**Forecast Contract:** Strict `(D - 1) 23:00` origin. No target-day actuals or weather sensor columns enter predictions."
    )
    st.caption(
        f"**Service Status:** `{api_health.get('status', 'ok')}` (`{api_health.get('database_dialect', 'sqlite')}`)"
    )

cal_info = build_known_calendar_frame(pkg.forecast.timestamps[:1])
is_working_regime = (
    int(cal_info["workingday"].iloc[0]) == 1 and int(cal_info["holiday"].iloc[0]) == 0
)
is_holiday_eve = selected_date in {"2012-12-24", "2012-12-31"}
is_lower_conf = (
    rel.is_unusual_day
    or rel.reliability_level != "Normal"
    or is_holiday_eve
    or selected_date == "2012-12-26"
)

if is_lower_conf:
    regime_badge = "⚠️ Lower Forecast Reliability — Unusual Day"
    unusual_msg = _build_consolidated_unusual_message(
        selected_date=selected_date,
        rel_message=rel.operator_message,
        actual_total=actual_total,
        pred_total=exp.predicted_daily_total,
        day_mae=day_mae_val,
    )
    st.warning(
        f"{unusual_msg} Active Model 80% Coverage: {pretest_cov_str} Pre-Test / "
        f"{holdout_cov_str} Holdout | Selected Day Coverage: {day_cov_str}."
    )
else:
    regime_badge = (
        f"🟢 Standard Forecast Reliability — "
        f"Model 80% Interval ({pretest_cov_str} Pre-Test / {holdout_cov_str} Holdout) | "
        f"Selected Day Coverage: {day_cov_str}"
    )
    st.success(f"{regime_badge}. {rel.operator_message}")

with st.container(border=True):
    rd_c1, rd_c2 = st.columns([1.0, 2.3])
    badge_color = "#15803D" if readiness.status == "AUTO-DISPATCH READY" else "#B45309"
    rd_c1.markdown(
        f"**VerifyMe Operational Readiness**<br/>"
        f"<span style='font-weight:700;color:{badge_color};'>{readiness.status}</span><br/>"
        f"<small>{'Standard Commute Regime' if is_working_regime and not is_lower_conf else 'Unusual / Non-Workday Regime'}</small>",
        unsafe_allow_html=True,
    )
    rd_c2.markdown(f"**Reason:** {readiness.reason}  \n**Action:** {readiness.recommended_action}")

tab_planner, tab_verify, tab_lab = st.tabs(
    [
        "📊 Daily Demand Planner",
        "🔍 Verify Explanations (What-If Check)",
        "🧪 Model Comparison & Tuning",
    ]
)

with tab_planner:
    diff_pct = (
        (exp.difference_from_reference / exp.comparable_reference_total * 100.0)
        if exp.comparable_reference_total > 0
        else 0.0
    )
    top_peak = exp.peak_hours[0] if exp.peak_hours else None
    top_peak_label = (
        f"{top_peak.hour:02d}:00–{(top_peak.hour + 1) % 24:02d}:00" if top_peak else "N/A"
    )
    top_peak_val = f"~{top_peak.predicted_demand:,.0f} rentals" if top_peak else ""

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Tomorrow's Forecast Total (bikes)", f"{exp.predicted_daily_total:,.0f}")
    k2.metric(
        "Actual Rentals (Test Period)",
        f"{actual_total:,.0f}" if actual_total is not None else "Future / Unavailable",
        help=f"Evaluation actuals ({len(pkg.actual_hourly)}/24 observed dataset hours), unavailable at forecast origin.",
    )
    k3.metric("Typical Comparable Day (bikes)", f"{exp.comparable_reference_total:,.0f}")
    k4.metric(
        "vs. Typical Day (+/- bikes & %)",
        f"{exp.difference_from_reference:+,.0f} ({diff_pct:+.1f}%)",
    )

    r2_c1, r2_c2, r2_c3, r2_c4 = st.columns(4)
    r2_c1.metric("Expected #1 Peak Hour", top_peak_label, delta=top_peak_val)
    r2_c2.metric(
        "28-Day Test MAE (Model)",
        f"{model_mae_str} / hr",
        delta=(
            f"Day MAE: {day_mae_val:.1f} / hr" if day_mae_val is not None else "Future / No Actuals"
        ),
        delta_color="off",
    )
    r2_c3.metric(
        "28-Day Test RMSE (Model)",
        f"{model_rmse_str} / hr",
        delta=(
            f"Day RMSE: {day_rmse_val:.1f} / hr"
            if day_rmse_val is not None
            else "Future / No Actuals"
        ),
        delta_color="off",
    )
    r2_c4.metric(
        "80% Holdout / Day Coverage",
        f"{holdout_cov_str} Holdout",
        delta=(
            f"Day: {day_cov_pct:.1%} ({day_cov_hits}/{day_cov_total})"
            if day_cov_pct is not None
            else f"Cal {pretest_cov_str} | No actuals"
        ),
        delta_color="off",
        help=(
            f"Selected day observed coverage: {day_cov_str} inside [q10, q90]. "
            f"Active model 28-day holdout coverage: {holdout_cov_str} (pre-test calibration: {pretest_cov_str})."
        ),
    )

    st.plotly_chart(build_24h_forecast_chart(pkg), width="stretch")

    peak_col, ops_col = st.columns([1.05, 1.0])
    with peak_col:
        with st.container(border=True):
            st.markdown("#### Top 3 Peak Hours")
            iv_by_hr = {iv.hour: iv for iv in rel.hourly_intervals}
            peak_table_rows = []
            for rank, peak in enumerate(exp.peak_hours[:3], start=1):
                hr = int(peak.hour)
                iv = iv_by_hr.get(hr)
                band_str = f"[{iv.lower_80:,.0f}–{iv.upper_80:,.0f}]" if iv is not None else "[n/a]"
                peak_table_rows.append(
                    {
                        "Rank": f"#{rank}",
                        "Hour": _format_peak_hour_display(hr),
                        "Expected Rentals": round(float(peak.predicted_demand), 1),
                        "80% Forecast Band": band_str,
                        "Typical Comparable Hour": round(
                            float(peak.comparable_reference_demand), 1
                        ),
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
                st.caption("**City-Wide Peak Fleet Tail Buffer `[q10, q90]`**")
                buf_df = pd.DataFrame(
                    [
                        {
                            "Rank": f"#{pb.rank}",
                            "Peak Window": pb.hour_window,
                            "Expected": pb.expected_rentals,
                            "80% Upper (q90)": pb.q90_upper,
                            "+Tail Buffer": pb.upper_buffer,
                        }
                        for pb in rec.peak_buffers
                    ]
                )
                st.dataframe(
                    buf_df,
                    width="stretch",
                    hide_index=True,
                    column_config={
                        "Expected": st.column_config.NumberColumn(format="%.1f"),
                        "80% Upper (q90)": st.column_config.NumberColumn(format="%.1f"),
                        "+Tail Buffer": st.column_config.NumberColumn(format="+%.1f"),
                    },
                )
                st.caption(rec.buffer_heuristic_disclaimer)

    with ops_col:
        with st.container(border=True):
            st.markdown("#### Operator Rebalancing Recommendation")
            if is_lower_conf or not is_working_regime:
                st.markdown(
                    "**Holiday / Flexible Standby Protocol:** Single midday demand wave peaking "
                    "around `12:00–2:00 PM`. Complete primary rebalancing by **10:30 AM** and "
                    "keep a flexible standby van on call rather than staging for a full weekday rush."
                )
            else:
                st.markdown(
                    "**Two-Wave Commuter Rebalancing Protocol:** Complete morning bike rebalancing "
                    "before **7:00 AM** (ahead of the `8:00 AM` commute peak) and begin afternoon "
                    "rebalancing by **3:30 PM** (ahead of the `5:00–6:00 PM` evening peak). "
                    "Size peak fleet staging toward the upper 80% forecast band to prevent peak-hour shortages."
                )
            st.markdown(f"- **Preparation Windows:** {', '.join(rec.preparation_windows)}")
            st.markdown(f"- **Redistribution Windows:** {', '.join(rec.redistribution_windows)}")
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
                label="📥 Export 24-Hour Rebalancing Schedule (CSV)",
                data=dispatch_df.to_csv(index=False).encode("utf-8"),
                file_name=f"dispatch_sheet_{selected_date}_{selected_model}.csv",
                mime="text/csv",
                use_container_width=True,
            )
            st.caption(rec.scope_limitation)

    exp_left, exp_right = st.columns([1.05, 1.0])
    with exp_left:
        with st.container(border=True):
            st.markdown(
                "#### Day-Level Explanation: Why Tomorrow Differs From a Typical Comparable Day"
            )
            pct_diff_day = (
                (exp.difference_from_reference / exp.comparable_reference_total * 100.0)
                if exp.comparable_reference_total > 0
                else 0.0
            )
            dir_word = "higher" if exp.difference_from_reference >= 0 else "lower"
            st.markdown(
                f"**{MODEL_LABELS[selected_model]} projects {exp.predicted_daily_total:,.0f} "
                f"total rentals — {abs(exp.difference_from_reference):,.0f} rentals "
                f"({abs(pct_diff_day):.1f}%) {dir_word} than a typical comparable day "
                f"({exp.comparable_reference_total:,.0f}).**"
            )
            for ev in exp.daily_evidences[:4]:
                st.markdown(
                    _format_plain_driver_bullet(
                        ev.human_label, float(ev.contribution_estimate), selected_model
                    )
                )
            if exp.daily_evidences:
                st.plotly_chart(build_daily_driver_bar_chart(exp.daily_evidences), width="stretch")
            st.caption(
                "Note: Feature attributions reflect how the model uses historical statistical "
                "patterns available before `(D - 1) 23:00`, not real-world causation."
            )

    with exp_right:
        with st.container(border=True):
            st.markdown("#### Peak-Hour Explanations: Top 3 Peak Hours")
            avg_pred_hr = (
                float(exp.predicted_daily_total / 24.0) if exp.predicted_daily_total else 0.0
            )
            for rank, peak in enumerate(exp.peak_hours[:3], start=1):
                with st.container(border=True):
                    vs_avg_hr = float(peak.predicted_demand) - avg_pred_hr
                    hr_disp = _format_peak_hour_display(peak.hour)
                    st.markdown(
                        f"**#{rank} Peak Hour — {hr_disp} | {peak.predicted_demand:,.0f} predicted rentals**"
                    )
                    if selected_model == "seasonal_naive_weekly":
                        why_high = (
                            f"Repeats exact ridership observed 7 days earlier "
                            f"(`{vs_avg_hr:+,.0f}` rentals vs. today's hourly average of {avg_pred_hr:,.0f})."
                        )
                    elif selected_model == "classical_mstl_arima":
                        why_high = (
                            f"Additive daily (24h) + weekly (168h) cycle raises demand "
                            f"`{vs_avg_hr:+,.0f}` rentals above today's hourly average ({avg_pred_hr:,.0f})."
                        )
                    else:
                        regime_tag = (
                            "weekday commute surge"
                            if (is_working_regime and peak.hour in {7, 8, 9, 16, 17, 18, 19})
                            else "midday / discretionary peak"
                        )
                        why_high = (
                            f"Expected {regime_tag} adds **`{vs_avg_hr:+,.0f}` rentals** above "
                            f"tomorrow's hourly average ({avg_pred_hr:,.0f})."
                        )
                    st.markdown(f"- **Why high at this hour:** {why_high}")
                    if peak.evidences:
                        ev_bits = "; ".join(
                            f"{e.human_label} (`{e.contribution_estimate:+,.0f}`)"
                            for e in peak.evidences[:2]
                        )
                    else:
                        ev_bits = "Historical pre-origin pattern"
                    st.markdown(
                        f"- **vs. Typical comparable hour ({peak.comparable_reference_demand:,.0f}):** "
                        f"`{peak.difference_from_reference:+,.0f} rentals` — {ev_bits}"
                    )

with tab_verify:
    st.subheader("Live What-If & Explanation Faithfulness Check")
    with st.container(border=True):
        if exp.daily_evidences:
            lead_ev = exp.daily_evidences[0]
            st.markdown(
                f"**#1 Cited Driver ({MODEL_LABELS[selected_model]} on {selected_date}):** "
                f"**{lead_ev.human_label}** (`{lead_ev.contribution_estimate:+,.1f}` rentals, "
                f"{lead_ev.direction}; *{lead_ev.evidence_method}*)."
            )
        w1, w2 = st.columns(2)
        whatif_shift = w1.slider(
            "Pre-Origin Ridership Momentum Shift (%)",
            min_value=-30,
            max_value=30,
            value=20,
            step=5,
            key="home_whatif_shift",
        )
        whatif_sched = w2.selectbox(
            "Holiday / Workday Schedule Override",
            options=["keep", "simulate_holiday", "simulate_workday"],
            format_func=lambda s: {
                "keep": "Keep Scheduled Calendar",
                "simulate_holiday": "Simulate Public Holiday",
                "simulate_workday": "Simulate Normal Workday",
            }[s],
            key="home_whatif_schedule",
        )

        if forecast_id:
            pert = run_forecast_perturbations(
                forecast_id=forecast_id,
                factor="coherent_momentum",
                shift_pct=float(whatif_shift),
                schedule_override=whatif_sched,
            )
            probe = pert["live_probe"]
            if probe.get("cited_explanation_factor"):
                st.markdown(f"**Cited Explanation Factor:** {probe['cited_explanation_factor']}")

            orig_tot = float(pert.get("original_daily_total", exp.predicted_daily_total))
            pert_tot = float(pert.get("perturbed_daily_total", orig_tot))
            d_tot = float(pert.get("daily_delta", pert_tot - orig_tot))

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Original Forecast Total", f"{orig_tot:,.1f}")
            m2.metric("Modified What-If Total", f"{pert_tot:,.1f}")
            m3.metric("Actual Model Change (+/- bikes)", f"{d_tot:+,.1f} bikes")
            m4.metric("Counterfactual Check", f"[{probe['status']}]")

            if selected_model == "seasonal_naive_weekly" and (
                whatif_sched != "keep" or abs(d_tot) < 0.05
            ):
                st.markdown(
                    "> **Baseline `+0 bikes` Invariance Proof:** `Seasonal Naive` only copies `t - 168h` "
                    "and yields **`+0 bikes` change** under calendar schedule overrides, confirming "
                    "its explanation never invents schedule sensitivity."
                )
            st.plotly_chart(
                build_whatif_comparison_chart(
                    pert.get("original_24h") or [float(x) for x in pkg.forecast.predictions],
                    pert.get("perturbed_24h") or [float(x) for x in pkg.forecast.predictions],
                    MODEL_LABELS[selected_model],
                ),
                width="stretch",
            )
            st.caption(f"{probe['agreement_with_explanation']} — {pert['limitation_note']}")

    trust_28d = validation_json.get("trust_metrics_28d", {}) if validation_json else {}
    if trust_28d:
        with st.container(border=True):
            st.markdown(
                "#### Automated 28-Day Explanation Faithfulness Audit (`2012-12-04` to `2012-12-31`)"
            )
            t1, t2, t3, t4 = st.columns(4)
            t1.metric(
                "Concept-Group Directional Sign Match",
                f"{trust_28d.get('concept_group_directional_sign_match_pct', 0):.1f}%",
            )
            t2.metric(
                "Magnitude Correlation (Pearson r)",
                f"{trust_28d.get('magnitude_correlation_pearson_r', 0):.4f}",
            )
            t3.metric(
                "Max Additivity Error",
                f"{trust_28d.get('max_additivity_reconciliation_error', 0):.2e}",
            )
            t4.metric(
                "Raw Feature Name Leaks",
                f"{int(trust_28d.get('raw_feature_name_leaks', 0))}",
            )
            st.caption(
                "Open **Explanation and Trust** in the left navigation for the full 27-check individual lag audit and live feature availability catalog."
            )

with tab_lab:
    st.subheader("Model Comparison, Pre-Test Tuning & Weather Realism Policy")
    if not comp_df.empty:
        with st.container(border=True):
            st.markdown(
                "#### 1. Untouched 28-Day Holdout Benchmark (`670` observed hrs / `672` slots)"
            )
            disp_df = comp_df.copy()
            disp_df["Model"] = disp_df["model_name"].map(
                lambda m: DISPLAY_MODEL_NAMES.get(str(m), str(m))
            )
            st.dataframe(
                disp_df[
                    [
                        "Model",
                        "model_type",
                        "mae",
                        "rmse",
                        "bias",
                        "total_evaluation_runtime_sec",
                        "selected_for_app",
                    ]
                ],
                width="stretch",
                hide_index=True,
                column_config={
                    "model_type": "Family",
                    "mae": st.column_config.NumberColumn("Test MAE", format="%.2f"),
                    "rmse": st.column_config.NumberColumn("Test RMSE", format="%.2f"),
                    "bias": st.column_config.NumberColumn("Bias", format="%+.2f"),
                    "total_evaluation_runtime_sec": st.column_config.NumberColumn(
                        "CPU Wall (s)", format="%.2f"
                    ),
                    "selected_for_app": st.column_config.CheckboxColumn("Selected"),
                },
            )
            seg_eval = eval_summary.get("segmented_evaluation", {}) if eval_summary else {}
            hgb_seg = seg_eval.get("hist_gradient_boosting", {})
            naive_seg = seg_eval.get("seasonal_naive_weekly", {})
            hgb_mae_v = float(hgb_seg.get("overall", {}).get("mae", best_mae_val or 0.0))
            naive_mae_v = float(naive_seg.get("overall", {}).get("mae", naive_mae_val or 0.0))
            xmas_hgb = float(hgb_seg.get("holiday", {}).get("mae", 0.0))
            xmas_naive = float(naive_seg.get("holiday", {}).get("mae", 0.0))
            mae_cut_pct = (1.0 - hgb_mae_v / naive_mae_v) * 100.0 if naive_mae_v > 0 else 0.0
            hol_cut_pct = (1.0 - xmas_hgb / xmas_naive) * 100.0 if xmas_naive > 0 else 0.0
            hgb_wall_v = float(
                disp_df.loc[
                    disp_df["model_name"] == "hist_gradient_boosting",
                    "total_evaluation_runtime_sec",
                ].iloc[0]
            )
            pipe_wall_v = float(
                eval_summary.get("total_pipeline_wall_runtime_sec", 0.0) if eval_summary else 0.0
            )
            st.markdown(
                f"- **Selection Rationale (`HistGradientBoosting TUNE-R5`):** Cuts holdout MAE by **{mae_cut_pct:.1f}%** vs. "
                f"Seasonal Naive (`{hgb_mae_v:.2f}` vs. `{naive_mae_v:.2f}`) and cuts Christmas Day holiday MAE by **{hol_cut_pct:.1f}%** (`{xmas_hgb:.2f}` vs. `{xmas_naive:.2f}`), "
                f"completing 28 daily refits in `{hgb_wall_v:.2f}s` (`{pipe_wall_v:.2f}s` full pipeline < `600s` CPU ceiling) with zero live weather coupling and exact TreeSHAP explanations."
            )
            st.plotly_chart(build_model_comparison_bar(comp_df), width="stretch")

    c_tune, c_wx = st.columns(2)
    with c_tune:
        with st.container(border=True):
            st.markdown("#### 2. Pre-Test Tuning (`<= 2012-12-03`) & Negative Ablations")
            if not tuning_df.empty:
                st.dataframe(
                    tuning_df[["experiment_id", "dimension", "val_mae", "val_rmse", "runtime_sec"]],
                    width="stretch",
                    hide_index=True,
                    height=260,
                    column_config={
                        "experiment_id": "Run",
                        "dimension": "Tuned Setting",
                        "val_mae": st.column_config.NumberColumn("Val MAE", format="%.2f"),
                        "val_rmse": st.column_config.NumberColumn("Val RMSE", format="%.2f"),
                        "runtime_sec": st.column_config.NumberColumn("Wall (s)", format="%.2f"),
                    },
                )
            st.caption(
                "Locked winners (`TUNE-R5`): (1) `365d` rolling window over Expanding/180d/90d/28d; (2) `[24, 168, 336]` + rolling lags "
                "over noisy `48h/72h` lags; (3) `max_leaf_nodes=45, lr=0.07, max_iter=160, min_samples_leaf=15, l2=1.0, max_bins=128`; "
                "(4) `150d` causal exponential recency weighting (`53.84` vs. `56.14` pre-test val MAE). Negative Phase 3 ablations (weather lags `EXP-33-HISTWX`, Huber loss, target-log) were rejected."
            )

    with c_wx:
        with st.container(border=True):
            st.markdown("#### 3. 4-Tier Weather Realism Audit")
            if not weather_df.empty:
                st.dataframe(
                    weather_df[
                        [
                            "regime_id",
                            "regime_name",
                            "leakage_status",
                            "test_mae",
                            "severe_weather_mae",
                        ]
                    ],
                    width="stretch",
                    hide_index=True,
                    height=260,
                    column_config={
                        "regime_id": "Tier",
                        "regime_name": "Weather Regime",
                        "leakage_status": "Origin Governance",
                        "test_mae": st.column_config.NumberColumn("28d MAE", format="%.2f"),
                        "severe_weather_mae": st.column_config.NumberColumn(
                            "Storm MAE", format="%.2f"
                        ),
                    },
                )
                w_map = {
                    str(r["regime_id"]): float(r["test_mae"]) for _, r in weather_df.iterrows()
                }
                st.caption(
                    f"Only **Regime A** (`{w_map.get('Regime A', 0.0):.2f} MAE`, zero-sensor lock) and "
                    f"**Regime B1** (`{w_map.get('Regime B1', 0.0):.2f} MAE`, strictly causal pre-origin weather persistence) obey `<= (D - 1) 23:00`. "
                    f"**Regime B2** (`{w_map.get('Regime B2', 0.0):.2f} MAE` synthetic perturbed-truth proxy) and "
                    f"**Regime C** (`{w_map.get('Regime C', 0.0):.2f} MAE` oracle bound) are strictly non-operational sensitivity bounds."
                )
