"""Page 1: Operator Planning — Fleet Capacity Assumptions & Hypothetical Scenarios."""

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

from components.state import (
    MODEL_LABELS,
    APIServiceUnavailableError,
    create_hypothetical_scenario,
    get_day_forecast_package,
    list_persisted_scenarios,
    load_calibrator,
    load_dataset_and_dates,
)
from components.theme import apply_dashboard_theme, render_page_header, render_reliability_banner
from mobility_demand.features.calendar import KNOWN_US_HOLIDAYS_2011_2012
from mobility_demand.forecasting.prediction_service import compute_peak_table_rows

st.set_page_config(page_title="Operator Planning | Bike-Share Demand Planner", layout="wide")
apply_dashboard_theme()

render_page_header(
    "Operator Planning & Capacity Stress Testing",
    "Bike-Share Demand Planner (Mobility Demand Modeling System) — Aggregate peak preparation, rebalancing staging windows, and hypothetical capacity scenarios.",
)

try:
    _, test_dates = load_dataset_and_dates()
    load_calibrator()
except FileNotFoundError as exc:
    st.error(str(exc))
    st.info(
        "Run `uv run python scripts/download_data.py` and `uv run python scripts/run_evaluation.py` first."
    )
    st.stop()


def _format_date_option(date_str: str) -> str:
    day_name = pd.Timestamp(date_str).strftime("%a")
    if date_str in KNOWN_US_HOLIDAYS_2011_2012:
        return f"{date_str} ({day_name}) — Public Holiday"
    return f"{date_str} ({day_name})"


with st.sidebar:
    st.header("Planning Target")
    selected_date = st.selectbox(
        "Target Planning Date",
        options=test_dates,
        index=0,
        format_func=_format_date_option,
    )
    selected_model = st.selectbox(
        "Forecasting Model",
        options=list(MODEL_LABELS.keys()),
        index=0,
        format_func=lambda k: MODEL_LABELS[k],
    )
    st.markdown("---")
    st.caption(
        "Scope guard: Inputs reflect city-wide aggregate hourly demand only. "
        "Station inventories, GPS telemetry, and EV battery levels are not in the dataset."
    )

try:
    pkg = get_day_forecast_package(selected_date, selected_model)
except APIServiceUnavailableError as exc:
    st.error(f"Forecast API backend unavailable: {exc}")
    st.stop()

exp = pkg.explanation
rel = pkg.reliability
rec = pkg.recommendation
run_meta = pkg.forecast.metadata
forecast_id = str(run_meta.get("forecast_id", ""))
peak_demand = float(pkg.forecast.predictions.max()) if len(pkg.forecast.predictions) else 0.0

render_reliability_banner(rel.reliability_level, rel.operator_message)

st.subheader("1. Peak Demand & Rebalancing Preparation Windows")
c_left, c_right = st.columns([1.05, 1.0])

with c_left:
    st.markdown("**Predicted Peak Demand Periods**")
    ref_map = {p.hour: p.comparable_reference_demand for p in exp.peak_hours}
    peak_rows = compute_peak_table_rows(
        pkg.forecast.predictions,
        pkg.forecast.timestamps,
        comparable_ref=ref_map,
    )
    st.dataframe(
        pd.DataFrame(peak_rows),
        width="stretch",
        hide_index=True,
        column_config={
            "Predicted Rentals": st.column_config.NumberColumn(format="%.1f"),
            "Comparable Reference": st.column_config.NumberColumn(format="%.1f"),
            "Delta vs. Reference": st.column_config.NumberColumn(format="%+.1f"),
        },
    )

with c_right:
    with st.container(border=True):
        st.markdown("**Operational Action Recommendations**")
        st.markdown(f"- **Peak Windows:** {', '.join(rec.peak_windows)}")
        st.markdown(f"- **Preparation Windows (T - 1h):** {', '.join(rec.preparation_windows)}")
        st.markdown(
            f"- **Redistribution Staging Windows:** {', '.join(rec.redistribution_windows)}"
        )
        for item in rec.action_items:
            st.markdown(f"- {item}")

if rec.peak_buffers:
    st.markdown("**Asymmetric Fleet Buffer Heuristic (Top-3 Peaks `[q10, q90]`)**")
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Rank": pb.rank,
                    "Peak Window": pb.hour_window,
                    "Expected Rentals": pb.expected_rentals,
                    "q10 Lower": pb.q10_lower,
                    "q90 Upper": pb.q90_upper,
                    "Upside Buffer (+Tail)": pb.upper_buffer,
                    "Aggregate Preparation": pb.suggested_preparation,
                }
                for pb in rec.peak_buffers
            ]
        ),
        width="stretch",
        hide_index=True,
        column_config={
            "Expected Rentals": st.column_config.NumberColumn(format="%.1f"),
            "q10 Lower": st.column_config.NumberColumn(format="%.1f"),
            "q90 Upper": st.column_config.NumberColumn(format="%.1f"),
            "Upside Buffer (+Tail)": st.column_config.NumberColumn(format="+%.1f"),
        },
    )
    st.caption(rec.buffer_heuristic_disclaimer)

st.caption(rec.scope_limitation)

st.markdown("---")
st.subheader("2. Capacity Assumptions & Hypothetical Shortage / Surplus Scenarios")
st.info(
    "All scenarios below are **HYPOTHETICAL SIMULATIONS** (`is_hypothetical = true`). "
    "They compare assumed system-wide active fleet capacity against demand multipliers without modifying official forecasts or fabricating station-level dock records."
)

col_shortage, col_surplus = st.columns(2)
with col_shortage:
    with st.container(border=True):
        st.markdown("**Hypothetical Shortage Preset (Peak Demand Surge)**")
        shortage_cap = max(100, int(round(peak_demand * 0.90 / 50.0) * 50))
        shortage_peak = round(peak_demand * 1.35, 1)
        shortage_util = round((shortage_peak / max(1, shortage_cap)) * 100.0, 1)
        st.metric(
            "Surge Peak vs. Assumed Fleet (+35% Demand)",
            f"{shortage_peak:,.0f} rides / hr",
            delta=f"{shortage_util:.1f}% utilization vs {shortage_cap:,} bikes (Shortage Risk)",
            delta_color="inverse",
        )
        if st.button("Save Hypothetical Shortage Scenario", key="btn_shortage"):
            res = create_hypothetical_scenario(
                base_forecast_run_id=forecast_id,
                scenario_name=f"Shortage Stress (+35% Surge on {selected_date})",
                demand_multiplier=1.35,
                fleet_capacity=shortage_cap,
                notes="Hypothetical peak-capacity deficit stress test via FastAPI /scenarios.",
            )
            st.warning(
                f"Saved `{res['scenario_name']}` ({res['capacity_utilization_pct']:.1f}% utilization)."
            )

with col_surplus:
    with st.container(border=True):
        st.markdown("**Hypothetical Surplus Preset (Soft Demand / High Readiness)**")
        surplus_cap = max(200, int(round(peak_demand * 1.40 / 50.0) * 50))
        surplus_peak = round(peak_demand * 0.75, 1)
        surplus_util = round((surplus_peak / max(1, surplus_cap)) * 100.0, 1)
        st.metric(
            "Low-Demand Peak vs. Assumed Fleet (-25% Demand)",
            f"{surplus_peak:,.0f} rides / hr",
            delta=f"{surplus_util:.1f}% utilization vs {surplus_cap:,} bikes (Surplus Capacity)",
        )
        if st.button("Save Hypothetical Surplus Scenario", key="btn_surplus"):
            res = create_hypothetical_scenario(
                base_forecast_run_id=forecast_id,
                scenario_name=f"Surplus Readiness (-25% Soft Day on {selected_date})",
                demand_multiplier=0.75,
                fleet_capacity=surplus_cap,
                notes="Hypothetical maintenance/surplus buffer check via FastAPI /scenarios.",
            )
            st.success(
                f"Saved `{res['scenario_name']}` ({res['capacity_utilization_pct']:.1f}% utilization)."
            )

with st.form("custom_planning_scenario_form"):
    st.markdown("**Custom Hypothetical Capacity Stress Test**")
    f1, f2, f3 = st.columns([1.4, 1.0, 1.0])
    sc_name = f1.text_input("Scenario Label", value=f"Custom Shift Plan ({selected_date})")
    sc_mult = f2.number_input(
        "Demand Multiplier", min_value=0.25, max_value=3.0, value=1.15, step=0.05
    )
    sc_cap = f3.number_input(
        "Assumed Active Fleet",
        min_value=100,
        max_value=50000,
        value=max(500, int(round(peak_demand / 50.0) * 50)),
        step=50,
    )
    sc_notes = st.text_input(
        "Operator Assumption Notes", value="Aggregate network capacity test; non-station level."
    )
    submitted = st.form_submit_button("Persist Custom Scenario via FastAPI")

if submitted and forecast_id:
    try:
        saved = create_hypothetical_scenario(
            base_forecast_run_id=forecast_id,
            scenario_name=sc_name.strip() or "Custom Stress Test",
            demand_multiplier=float(sc_mult),
            fleet_capacity=int(sc_cap),
            notes=sc_notes,
        )
        status_regime = (
            "SHORTAGE RISK (>100%)"
            if saved["capacity_utilization_pct"] > 100.0
            else (
                "SURPLUS BUFFER (<70%)"
                if saved["capacity_utilization_pct"] < 70.0
                else "BALANCED CAPACITY"
            )
        )
        st.success(
            f"Persisted `{saved['scenario_name']}` | Daily Total: **{saved['adjusted_daily_total']:,.0f}** | "
            f"Peak Load: **{saved['adjusted_peak_demand']:,.1f}** | **{saved['capacity_utilization_pct']:.1f}% ({status_regime})**"
        )
        st.caption(saved["disclaimer"])
    except APIServiceUnavailableError as exc:
        st.error(f"Unable to persist scenario: {exc}")

st.markdown("---")
st.subheader("3. Persisted Hypothetical Scenarios Ledger (`GET /scenarios`)")
try:
    scenario_rows = list_persisted_scenarios(limit=15)
    if scenario_rows:
        df_sc = pd.DataFrame(scenario_rows)
        df_sc["regime"] = df_sc["capacity_utilization_pct"].map(
            lambda u: (
                "Shortage (>100%)" if u > 100.0 else ("Surplus (<70%)" if u < 70.0 else "Balanced")
            )
        )
        st.dataframe(
            df_sc[
                [
                    "scenario_name",
                    "demand_multiplier",
                    "fleet_capacity",
                    "adjusted_daily_total",
                    "adjusted_peak_demand",
                    "capacity_utilization_pct",
                    "regime",
                    "is_hypothetical",
                ]
            ],
            width="stretch",
            hide_index=True,
            column_config={
                "scenario_name": "Scenario",
                "demand_multiplier": st.column_config.NumberColumn("Multiplier", format="%.2fx"),
                "fleet_capacity": st.column_config.NumberColumn("Assumed Fleet", format="%d"),
                "adjusted_daily_total": st.column_config.NumberColumn(
                    "Adj. Daily Total", format="%,.0f"
                ),
                "adjusted_peak_demand": st.column_config.NumberColumn(
                    "Adj. Peak / hr", format="%.1f"
                ),
                "capacity_utilization_pct": st.column_config.NumberColumn(
                    "Peak Util %", format="%.1f%%"
                ),
                "regime": "Capacity Regime",
                "is_hypothetical": st.column_config.CheckboxColumn("Hypothetical"),
            },
        )
    else:
        st.caption(
            "No hypothetical planning scenarios persisted yet for this session. Trigger a preset or custom scenario above."
        )
except APIServiceUnavailableError as exc:
    st.warning(f"Could not fetch persisted scenarios: {exc}")
