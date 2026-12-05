"""Page 2: Model Laboratory — Accuracy, Runtime, Tuning & Selection Evidence."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from components.charts import build_model_comparison_bar, build_runtime_vs_accuracy_chart
from components.state import (
    load_evaluation_summary,
    load_model_comparison_df,
    load_tuning_experiments_df,
)

st.set_page_config(page_title="Model Laboratory | Mobility Demand", layout="wide")

st.title("Model Laboratory & Benchmarking")
st.caption(
    "All three approaches evaluated on identical untouched 28-day rolling test timestamps. "
    "Tuning was conducted strictly on pre-test validation data."
)

comp_df = load_model_comparison_df()
eval_summary = load_evaluation_summary()
tuning_df = load_tuning_experiments_df()

if comp_df.empty:
    st.warning("Model comparison artifacts not found. Run `scripts/run_evaluation.py` first.")
    st.stop()

st.subheader("28-Day Untouched Test Results")
display_cols = [
    "model_name",
    "model_type",
    "mae",
    "rmse",
    "bias",
    "training_runtime_sec",
    "inference_runtime_sec",
    "total_evaluation_runtime_sec",
    "selected_for_app",
    "trade_offs",
]
st.dataframe(comp_df[display_cols], width="stretch", hide_index=True)

c1, c2 = st.columns(2)
with c1:
    st.plotly_chart(build_model_comparison_bar(comp_df), width="stretch")
with c2:
    st.plotly_chart(build_runtime_vs_accuracy_chart(comp_df), width="stretch")

if eval_summary:
    st.info(
        f"**Test Window:** {eval_summary.get('test_date_range')} ({eval_summary.get('test_days')} days) | "
        f"**Combined Evaluation Wall Runtime:** {eval_summary.get('total_pipeline_wall_runtime_sec')}s "
        f"(Under 10-minute CPU budget: `{eval_summary.get('under_10_min_cpu_budget')}`)"
    )

    st.subheader("Segmented Test Accuracy (Working Days, Weekends, Peaks & Holidays)")
    seg_rows = []
    for model_name, seg in eval_summary.get("segmented_evaluation", {}).items():
        seg_rows.append(
            {
                "Model": model_name,
                "Overall MAE": seg.get("overall", {}).get("mae"),
                "Working-Day MAE": seg.get("workingday", {}).get("mae"),
                "Weekend / Non-Working MAE": seg.get("non_workingday", {}).get("mae"),
                "Peak Hours (08,17,18) MAE": seg.get("peak_hours_08_17_18", {}).get("mae"),
                "Holiday MAE": seg.get("holiday", {}).get("mae"),
                "Daily Total MAE": seg.get("daily_total", {}).get("mae"),
            }
        )
    if seg_rows:
        st.dataframe(pd.DataFrame(seg_rows), width="stretch", hide_index=True)

st.subheader("Selected Model Justification & Classical Screening Notes")
col_a, col_b = st.columns(2)
with col_a:
    st.markdown(
        """
**Why `hist_gradient_boosting` (`TUNE-C4`) Was Selected:**
- Lowest error across every evaluated slice (**MAE 41.11 / RMSE 68.28** vs. Baseline `62.88 / 110.18`).
- **82.1% holiday MAE reduction** on Christmas Day (`35.34` vs. `197.35` baseline) via known-ahead holiday & working-day features.
- Fast live day-ahead inference (`3.65s` across 28 days) and exact additive TreeSHAP attribution.
        """
    )
with col_b:
    st.markdown(
        """
**Rejected / Failed Classical Screening Experiments (Pre-Test 7d):**
- `Pure SARIMA(1,0,1)(1,1,1,24)`: MAE `72.13`, `104.52s` for 7 days (~420s projected) with non-stationary estimation warnings; misses 168h weekly cycle.
- `Dynamic Harmonic ARIMAX(2,0,1)`: MAE `62.49`, `44.81s` for 7 days.
- Retained `MSTL(24,168) + ARIMA(2,0,1)` (7d MAE `56.48`, `16.52s`) as Model C; trails ML on 28d test (`67.39`) because univariate decomposition cannot model holidays.
        """
    )

st.subheader("Pre-Test Chronological Tuning Experiments (HistGBR)")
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
    )
