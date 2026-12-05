"""Cached data and artifact loaders for the Streamlit operations dashboard."""

from __future__ import annotations

import json
from typing import Any

import joblib
import pandas as pd
import streamlit as st

from mobility_demand.config import DEFAULT_CONFIG
from mobility_demand.data.loader import load_hourly_data
from mobility_demand.forecasting.prediction_service import (
    DayForecastPackage,
    build_selectable_model,
    create_forecast_package_for_day,
)
from mobility_demand.forecasting.splits import split_final_test_days
from mobility_demand.uncertainty import ResidualCalibrator

MODEL_LABELS: dict[str, str] = {
    "hist_gradient_boosting": "Gradient Boosting Forecaster (Selected Best Model)",
    "seasonal_naive_weekly": "Same-Hour Last Week Baseline",
    "classical_mstl_arima": "Classical Multi-Seasonal Benchmark (MSTL + ARIMA)",
}


@st.cache_data(show_spinner=False)
def load_dataset_and_dates() -> tuple[pd.DataFrame, list[str]]:
    """Load validated hourly data and final 28-day test calendar dates."""
    df = load_hourly_data()
    split = split_final_test_days(df, test_days=DEFAULT_CONFIG.test_days)
    return df, split.test_dates


@st.cache_resource(show_spinner=False)
def load_calibrator() -> ResidualCalibrator:
    """Load pre-test calibrated residual uncertainty object."""
    path = DEFAULT_CONFIG.artifacts_dir / "evaluation" / "pretest_residual_calibrator.joblib"
    if not path.exists():
        raise FileNotFoundError(
            f"Pre-test residual calibrator not found at {path}. Run scripts/run_evaluation.py first."
        )
    return joblib.load(path)


@st.cache_data(show_spinner=False)
def load_evaluation_summary() -> dict[str, Any]:
    """Load persisted 28-day model comparison and segmented metrics."""
    path = DEFAULT_CONFIG.reports_dir / "evaluation_summary.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_model_comparison_df() -> pd.DataFrame:
    """Load model comparison table."""
    path = DEFAULT_CONFIG.reports_dir / "model_comparison.csv"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def load_tuning_experiments_df() -> pd.DataFrame:
    """Load pre-test chronological tuning experiment log."""
    path = DEFAULT_CONFIG.experiments_results_dir / "tuning_experiments.csv"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def load_explanation_validation_json() -> dict[str, Any]:
    """Load persisted perturbation validation report."""
    path = DEFAULT_CONFIG.reports_dir / "explanation_validation.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_resource(show_spinner=False)
def get_day_forecast_package(target_date: str, model_key: str) -> DayForecastPackage:
    """Compute a live, strictly origin-isolated forecast package for ``target_date``."""
    df, _ = load_dataset_and_dates()
    calibrator = load_calibrator()
    model = build_selectable_model(model_key, random_seed=DEFAULT_CONFIG.random_seed)
    return create_forecast_package_for_day(
        full_df=df,
        target_date=target_date,
        model=model,
        calibrator=calibrator,
        include_actuals=True,
    )
