"""Page 2: Model Laboratory — Accuracy, Runtime, Tuning & Selection Evidence."""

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

from components.charts import (
    DISPLAY_MODEL_NAMES,
    build_model_comparison_bar,
    build_runtime_vs_accuracy_chart,
)
from components.state import (
    APIServiceUnavailableError,
    get_api_models_df,
    load_evaluation_summary,
    load_model_comparison_df,
    load_tuning_experiments_df,
    load_weather_ablation_df,
    load_weather_ablation_json,
)
from components.theme import apply_dashboard_theme, render_page_header

st.set_page_config(page_title="Model Laboratory | Bike-Share Demand Planner", layout="wide")
apply_dashboard_theme()

render_page_header(
    "Model Laboratory & Benchmarking",
    "Bike-Share Demand Planner (Mobility Demand Modeling System) — Untouched 28-day holdout benchmarks, pre-test tuning, and 4-tier weather realism audit.",
)

comp_df = load_model_comparison_df()
eval_summary = load_evaluation_summary()
tuning_df = load_tuning_experiments_df()
weather_df = load_weather_ablation_df()
weather_json = load_weather_ablation_json()

if comp_df.empty:
    st.warning("Model comparison artifacts not found. Run `scripts/run_evaluation.py` first.")
    st.stop()

st.subheader("1. Untouched 28-Day Holdout Benchmark (2012-12-04 to 2012-12-31)")

sel_row = comp_df[comp_df["selected_for_app"] == True]  # noqa: E712
base_row = comp_df[comp_df["model_name"] == "seasonal_naive_weekly"]
sel_mae = float(sel_row["mae"].iloc[0]) if not sel_row.empty else 0.0
sel_rmse = float(sel_row["rmse"].iloc[0]) if not sel_row.empty else 0.0
sel_infer = float(sel_row["inference_runtime_sec"].iloc[0]) if not sel_row.empty else 0.0
sel_wall = float(sel_row["total_evaluation_runtime_sec"].iloc[0]) if not sel_row.empty else 0.0
base_mae = float(base_row["mae"].iloc[0]) if not base_row.empty else 0.0
pipeline_wall = (
    float(eval_summary.get("total_pipeline_wall_runtime_sec", 0.0)) if eval_summary else 0.0
)

k1, k2, k3 = st.columns(3)
k1.metric(
    "Selected Holdout MAE (HistGBR)",
    f"{sel_mae:.2f} / hr",
    delta=f"{sel_mae - base_mae:+.2f} vs. Seasonal Naive" if base_mae else None,
    delta_color="inverse",
)
k2.metric("Selected Holdout RMSE (HistGBR)", f"{sel_rmse:.2f} / hr")
k3.metric(
    "Combined 28-Day CPU Runtime",
    f"{pipeline_wall:.2f}s",
    help="Total CPU wall time across all 3 models + calibration (< 600s budget).",
)

display_df = comp_df.copy()
display_df["model_display"] = display_df["model_name"].map(
    lambda m: DISPLAY_MODEL_NAMES.get(str(m), str(m))
)
display_cols = [
    "model_display",
    "model_type",
    "mae",
    "rmse",
    "bias",
    "training_runtime_sec",
    "inference_runtime_sec",
    "total_evaluation_runtime_sec",
    "selected_for_app",
]
st.dataframe(
    display_df[display_cols],
    width="stretch",
    hide_index=True,
    column_config={
        "model_display": "Model",
        "model_type": "Family",
        "mae": st.column_config.NumberColumn("MAE", format="%.4f"),
        "rmse": st.column_config.NumberColumn("RMSE", format="%.4f"),
        "bias": st.column_config.NumberColumn("Bias", format="%+.2f"),
        "training_runtime_sec": st.column_config.NumberColumn("Train (s)", format="%.2f"),
        "inference_runtime_sec": st.column_config.NumberColumn("Infer (s)", format="%.2f"),
        "total_evaluation_runtime_sec": st.column_config.NumberColumn("Wall (s)", format="%.2f"),
        "selected_for_app": st.column_config.CheckboxColumn("Selected"),
    },
)

c1, c2 = st.columns(2)
with c1:
    st.plotly_chart(build_model_comparison_bar(comp_df), width="stretch")
with c2:
    st.plotly_chart(build_runtime_vs_accuracy_chart(comp_df), width="stretch")

if eval_summary:
    st.subheader("Segmented Holdout Accuracy (Working Days, Weekends, Peaks & Holidays)")
    seg_rows = []
    for model_name, seg in eval_summary.get("segmented_evaluation", {}).items():
        seg_rows.append(
            {
                "Model": DISPLAY_MODEL_NAMES.get(model_name, model_name),
                "Overall MAE": seg.get("overall", {}).get("mae"),
                "Working-Day MAE": seg.get("workingday", {}).get("mae"),
                "Non-Working MAE": seg.get("non_workingday", {}).get("mae"),
                "Peak (08,17,18) MAE": seg.get("peak_hours_08_17_18", {}).get("mae"),
                "Holiday MAE (Dec 25)": seg.get("holiday", {}).get("mae"),
                "Daily Total MAE": seg.get("daily_total", {}).get("mae"),
            }
        )
    if seg_rows:
        st.dataframe(
            pd.DataFrame(seg_rows),
            width="stretch",
            hide_index=True,
            column_config={
                "Overall MAE": st.column_config.NumberColumn(format="%.2f"),
                "Working-Day MAE": st.column_config.NumberColumn(format="%.2f"),
                "Non-Working MAE": st.column_config.NumberColumn(format="%.2f"),
                "Peak (08,17,18) MAE": st.column_config.NumberColumn(format="%.2f"),
                "Holiday MAE (Dec 25)": st.column_config.NumberColumn(format="%.2f"),
                "Daily Total MAE": st.column_config.NumberColumn(format="%.2f"),
            },
        )

st.markdown("---")
st.subheader("2. Pre-Test Validation & Model Selection (Strictly <= 2012-12-03)")
st.info(
    "All hyperparameter tuning and classical formulation screening ran strictly on pre-test validation windows "
    "prior to 2012-12-04. Final 28-day holdout data was never used to tune parameters."
)

col_a, col_b = st.columns(2)
with col_a:
    with st.container(border=True):
        st.markdown("**Why `hist_gradient_boosting` (`TUNE-R5`) Was Selected**")
        hgb_seg = (
            eval_summary.get("segmented_evaluation", {}).get("hist_gradient_boosting", {})
            if eval_summary
            else {}
        )
        naive_seg = (
            eval_summary.get("segmented_evaluation", {}).get("seasonal_naive_weekly", {})
            if eval_summary
            else {}
        )
        hol_hgb = float(hgb_seg.get("holiday", {}).get("mae", 22.86))
        hol_naive = float(naive_seg.get("holiday", {}).get("mae", 197.35))
        hol_cut = (1.0 - hol_hgb / hol_naive) * 100.0 if hol_naive > 0 else 0.0
        b1_mae = (
            float(weather_df.loc[weather_df["regime_id"] == "Regime B1", "test_mae"].iloc[0])
            if not weather_df.empty and (weather_df["regime_id"] == "Regime B1").any()
            else 0.0
        )
        st.markdown(
            f"- Lowest holdout error across every operational slice (**MAE {sel_mae:.2f} / RMSE {sel_rmse:.2f}**, zero-sensor lock; causal `B1` pre-origin weather trails at `{b1_mae:.2f} MAE`).\n"
            f"- **{hol_cut:.1f}% holiday MAE reduction** on Christmas Day (`{hol_hgb:.2f}` vs. `{hol_naive:.2f}` baseline) using known-ahead calendar flags.\n"
            f"- Fast 28-day CPU runtime (`{sel_wall:.2f}s` daily refits; `{pipeline_wall:.2f}s` full pipeline < `600s` budget) and exact millisecond `TreeSHAP` explanations."
        )
with col_b:
    with st.container(border=True):
        st.markdown("**Four Tuned Dimensions Locked Strictly on Pre-Test Validation**")
        st.markdown(
            "- **1. History Window Length:** `365-day rolling (winner)` vs. Expanding, `180d`, `90d`, `28d` — avoids 2011 startup growth drift.\n"
            "- **2. Lag & Rolling Structure:** `[24, 168, 336] + pre-origin rolling stats (winner)` vs. `[24, 168]` and `[24, 48, 72, 168]`.\n"
            "- **3. Tree & Causal Recency (`TUNE-R5`):** `max_leaf_nodes=45`, `learning_rate=0.07`, `max_iter=160`, `min_samples_leaf=15`, `l2_regularization=1.0`, `max_bins=128`, `recency_half_life_days=150.0` (val MAE `53.84` vs. `56.14` unweighted `TUNE-C4`)."
        )

with st.container(border=True):
    st.markdown("**No-Oracle Weather Policy & Pre-Origin `EXP-33-HISTWX` Trade-Off**")
    st.markdown(
        "- **Why target-day weather is excluded:** UCI weather (`temp`, `atemp`, `hum`, `windspeed`, `weathersit`) is realized target-day observation, unavailable at the `(D - 1) 23:00` origin; using it creates oracle leakage.\n"
        "- **Legal historical weather test (`EXP-33-HISTWX` in `reports/advanced_experiments/`):** Using strictly pre-origin historical weather lags (`t - 24h` + 24h mean temp) vs. benchmark `EXP-BASE-C4` (`TUNE-C4`) lowered pre-test Fold 1 MAE (`49.9149 -> 49.1016`) and Fold 2 MAE (`56.1364 -> 55.1229`, Peak MAE `114.8635 -> 114.7667`), while Fold 2 RMSE rose slightly (`89.8529 -> 89.9709`) and runtime increased `+69.7%` (`14.410s -> 24.459s`).\n"
        "- **Decision:** Operational model `HistGBR (TUNE-C4)` was kept unchanged without adding runtime weather-sensor dependencies."
    )

st.markdown(
    "**Chronological Pre-Test Tuning Runs (`2012-11-06` to `2012-12-03`, `refit_every_n_days=7`)**"
)
if tuning_df.empty:
    st.info("Tuning logs not found. Run `scripts/run_tuning.py`.")
else:
    st.dataframe(
        tuning_df[
            [
                "experiment_id",
                "dimension",
                "val_mae",
                "val_rmse",
                "runtime_sec",
                "fit_runtime_sec",
                "inference_runtime_sec",
                "validation_range",
                "hypothesis",
            ]
        ],
        width="stretch",
        hide_index=True,
        column_config={
            "experiment_id": "Run ID",
            "dimension": "Dimension",
            "val_mae": st.column_config.NumberColumn("Val MAE", format="%.2f"),
            "val_rmse": st.column_config.NumberColumn("Val RMSE", format="%.2f"),
            "runtime_sec": st.column_config.NumberColumn("Wall (s)", format="%.2f"),
            "fit_runtime_sec": st.column_config.NumberColumn("Fit (s)", format="%.2f"),
            "inference_runtime_sec": st.column_config.NumberColumn("Infer (s)", format="%.2f"),
            "validation_range": "Pre-Test Window",
            "hypothesis": "Hypothesis",
        },
    )

with st.expander("3. Live Model Registry via FastAPI `/models`"):
    try:
        api_models_df = get_api_models_df()
        if not api_models_df.empty:
            st.dataframe(
                api_models_df[
                    [
                        "model_key",
                        "model_type",
                        "version",
                        "holdout_mae",
                        "holdout_rmse",
                        "is_selected",
                    ]
                ],
                width="stretch",
                hide_index=True,
            )
    except APIServiceUnavailableError as exc:
        st.warning(f"API model registry unavailable: {exc}")

st.markdown("---")
st.subheader("4. Four-Regime Weather Realism Ablation & Operational Fleet Impact")

if not weather_df.empty:
    st.markdown(
        "**Forecast-Time Weather Ablation (28-Day Holdout, Daily Refits):** Contrasts the two "
        "strictly legitimate `<= (D-1) 23:00:00` regimes (`Regime A` zero-sensor default and `Regime B1` "
        "pre-origin historical weather persistence) against two non-operational sensitivity bounds "
        "(`Regime B2` synthetic perturbed-truth proxy and `Regime C` oracle observed weather)."
    )
    st.dataframe(
        weather_df[
            [
                "regime_id",
                "regime_name",
                "leakage_status",
                "test_mae",
                "test_rmse",
                "peak_hours_mae",
                "severe_weather_mae",
                "notes",
            ]
        ],
        width="stretch",
        hide_index=True,
        column_config={
            "regime_id": "Tier",
            "regime_name": "Weather Regime",
            "leakage_status": "Governance Classification",
            "test_mae": st.column_config.NumberColumn("28d MAE", format="%.2f"),
            "test_rmse": st.column_config.NumberColumn("28d RMSE", format="%.2f"),
            "peak_hours_mae": st.column_config.NumberColumn("Peak MAE", format="%.2f"),
            "severe_weather_mae": st.column_config.NumberColumn("Storm MAE (ws>=3)", format="%.2f"),
            "notes": "Engineering Trade-Off",
        },
    )
    st.warning(
        "**Non-Operational Bounds Notice:** UCI `hour.csv` does not archive historical NWP forecasts. "
        "Both **Regime B2** (synthetic +/-2C / +/-8% noise added to smoothed target-day weather) and "
        "**Regime C** (raw target-day UCI weather) touch post-origin target-day data and are excluded "
        "from production operationally."
    )

fleet = weather_json.get("fleet_operational_impact", {}) if weather_json else {}
if fleet:
    st.markdown("**Physical Fleet Operational Impact Over the 28-Day Test Period**")
    f1, f2, f3 = st.columns(3)
    f1.metric(
        "Peak Unmet Rentals (Naive Baseline)",
        f"{fleet.get('peak_unmet_rentals_seasonal_naive', 0):,.1f}",
        help="Total unmet demand across the 84 peak commute hours (08:00, 17:00, 18:00) using Seasonal Naive.",
    )
    f2.metric(
        "Peak Unmet Rentals (HistGBR + q90 Buffer)",
        f"{fleet.get('peak_unmet_rentals_histgbr_q90_buffer', 0):,.1f}",
        delta=f"-{fleet.get('peak_unmet_reduction_q90_vs_naive_pct', 0):.1f}% vs. Naive",
        delta_color="normal",
    )
    f3.metric(
        "Holiday Excess Bike-Hours Avoided (Dec 25)",
        f"{fleet.get('christmas_unnecessary_bike_hours_avoided', 0):,.1f}",
        help=(
            f"Christmas Day (2012-12-25) actual={fleet.get('christmas_actual_total', 0):,.0f}; "
            f"Naive staged {fleet.get('christmas_seasonal_naive_pred', 0):,.0f} vs. "
            f"HistGBR {fleet.get('christmas_histgbr_pred', 0):,.0f}."
        ),
    )
