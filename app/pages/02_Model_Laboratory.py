"""Page 2: Model Laboratory — Accuracy, Runtime, Tuning & Selection Evidence."""

from __future__ import annotations

import pandas as pd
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
)
from components.theme import apply_dashboard_theme, render_page_header

st.set_page_config(page_title="Model Laboratory | Mobility Demand", layout="wide")
apply_dashboard_theme()

render_page_header(
    "Model Laboratory & Benchmarking",
    "Untouched 28-day daily-refit holdout results separated clearly from pre-test validation tuning.",
)

comp_df = load_model_comparison_df()
eval_summary = load_evaluation_summary()
tuning_df = load_tuning_experiments_df()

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
        st.markdown("**Why `hist_gradient_boosting` (`TUNE-C4`) Was Selected**")
        st.markdown(
            f"- Lowest holdout error across every operational slice (**MAE {sel_mae:.2f} / RMSE {sel_rmse:.2f}**).\n"
            "- **82.1% holiday MAE reduction** on Christmas Day (`35.34` vs. `197.35` baseline) using known-ahead calendar flags.\n"
            f"- Fast 28-day inference (`{sel_infer:.2f}s` total; `{sel_wall:.2f}s` daily-refit wall time) and exact `TreeSHAP` explanations."
        )
with col_b:
    with st.container(border=True):
        st.markdown("**Pre-Test 7-Day Classical Screening (`2012-11-27..12-03`)**")
        st.markdown(
            "- `Pure SARIMA(1,0,1)(1,1,1,24)`: MAE `72.13`, `104.52s` for 7 days (~420s projected) with convergence warnings.\n"
            "- `Dynamic Harmonic ARIMAX(2,0,1)`: MAE `62.49`, `44.81s` for 7 days.\n"
            "- Retained `MSTL(24,168) + ARIMA(2,0,1)` (7d MAE `56.48`, `16.52s`) as Model C; trails ML on holdout (`67.39`) on holiday shifts."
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
