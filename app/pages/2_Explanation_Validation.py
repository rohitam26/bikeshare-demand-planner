"""Explanation Validation via Controlled Factor Perturbations."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from components.state import (
    load_dataset_and_dates,
    load_explanation_validation_json,
)
from mobility_demand.config import DEFAULT_CONFIG
from mobility_demand.explainability import validate_histgbr_perturbations
from mobility_demand.forecasting.prediction_service import build_tuned_histgbr_from_summary
from mobility_demand.forecasting.splits import get_forecast_origin

st.set_page_config(page_title="Explanation Validation | Mobility Demand", layout="wide")

st.title("Explanation Validation (Counterfactual Perturbation Checks)")
st.caption(
    "Tests whether changing legitimate forecast-time inputs cited in explanations moves "
    "the model's predictions in the direction and magnitude described."
)

persisted = load_explanation_validation_json()
if persisted and "reports" in persisted:
    st.subheader("Persisted Perturbation Suite Across Representative Test Days")
    rows = []
    for rep in persisted["reports"]:
        for item in rep["results"]:
            rows.append(
                {
                    "Date": rep["forecast_date"],
                    "Check": item["check_name"],
                    "Factor Changed": item["human_label"],
                    "Original Value": item["original_value"],
                    "Perturbed Value": item["perturbed_value"],
                    "Original Pred": item["original_prediction"],
                    "New Pred": item["new_prediction"],
                    "Delta": item["prediction_delta"],
                    "Expected": item["expected_direction"],
                    "Observed": item["observed_direction"],
                    "Result": "PASS" if item["passed"] else "FAIL",
                    "Interpretation": item["interpretation"],
                }
            )
    if rows:
        df_rows = pd.DataFrame(rows)
        pass_cnt = int((df_rows["Result"] == "PASS").sum())
        st.metric("Perturbation Suite Pass Rate", f"{pass_cnt} / {len(df_rows)}")
        st.dataframe(df_rows, width="stretch", hide_index=True)

st.markdown("---")
st.subheader("Interactive Live Perturbation Lab")

try:
    full_df, test_dates = load_dataset_and_dates()
except FileNotFoundError as exc:
    st.warning(str(exc))
    st.stop()

col_a, col_b = st.columns(2)
with col_a:
    target_date = st.selectbox("Select Test Date to Inspect", options=test_dates, index=0)
with col_b:
    shift_pct = st.slider(
        "Perturb Previous-Week Same-Hour Demand (%)",
        min_value=-50,
        max_value=50,
        value=25,
        step=5,
    )

with st.spinner("Running live perturbation check on fitted model..."):
    origin = get_forecast_origin(target_date)
    work = full_df.copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"])
    history = work[work["timestamp"] <= origin].copy()
    model = build_tuned_histgbr_from_summary(random_seed=DEFAULT_CONFIG.random_seed).fit(
        history, origin
    )
    forecast = model.predict_day(history, target_date, origin)
    features_df = forecast.metadata["features"].copy()

    peak_idx = int(np.argmax(forecast.predictions))
    peak_hr = int(forecast.timestamps[peak_idx].hour)
    orig_pred = float(forecast.predictions[peak_idx])

    if "lag_168h" in features_df.columns:
        orig_val = float(features_df.loc[peak_idx, "lag_168h"])
        new_val = max(1.0, orig_val * (1.0 + shift_pct / 100.0))
        mod_df = features_df.iloc[[peak_idx]].copy()
        mod_df["lag_168h"] = new_val
        new_pred = float(np.clip(model.estimator.predict(mod_df)[0], 0.0, None))
        delta = new_pred - orig_pred

        m1, m2, m3 = st.columns(3)
        m1.metric(
            f"Peak Hour ({peak_hr:02d}:00) Previous-Week Demand",
            f"{new_val:.1f}",
            delta=f"{new_val - orig_val:+.1f} ({shift_pct:+d}%)",
        )
        m2.metric("Original Prediction", f"{orig_pred:.1f} rentals")
        m3.metric("Perturbed Prediction", f"{new_pred:.1f} rentals", delta=f"{delta:+.1f}")

    live_report = validate_histgbr_perturbations(model, features_df, forecast.timestamps)
    st.dataframe(
        pd.DataFrame([r.model_dump() for r in live_report.results])[
            [
                "check_name",
                "human_label",
                "original_value",
                "perturbed_value",
                "original_prediction",
                "new_prediction",
                "prediction_delta",
                "passed",
                "interpretation",
            ]
        ],
        width="stretch",
        hide_index=True,
    )
