"""Cached data and artifact loaders for the Streamlit operations dashboard."""

from __future__ import annotations

import json
from typing import Any

import joblib
import pandas as pd
import streamlit as st

from components.api_client import (
    APIServiceUnavailableError,
    MobilityAPIClient,
    package_from_api_detail,
)
from mobility_demand.config import DEFAULT_CONFIG
from mobility_demand.data.loader import load_hourly_data
from mobility_demand.forecasting.prediction_service import DayForecastPackage
from mobility_demand.forecasting.splits import split_final_test_days
from mobility_demand.uncertainty import ResidualCalibrator

__all__ = [
    "APIServiceUnavailableError",
    "MODEL_LABELS",
    "create_hypothetical_scenario",
    "get_api_client",
    "get_api_health",
    "get_api_models_df",
    "get_day_forecast_package",
    "list_persisted_forecasts",
    "list_persisted_scenarios",
    "load_calibrator",
    "load_dataset_and_dates",
    "load_evaluation_summary",
    "load_explanation_validation_json",
    "load_model_comparison_df",
    "load_tuning_experiments_df",
    "load_weather_ablation_df",
    "load_weather_ablation_json",
    "run_forecast_perturbations",
]

MODEL_LABELS: dict[str, str] = {
    "hist_gradient_boosting": "HistGradientBoosting (Selected Best)",
    "seasonal_naive_weekly": "Seasonal Naive (Same Hour Last Week Baseline)",
    "classical_mstl_arima": "Classical MSTL + ARIMA",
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


@st.cache_data(show_spinner=False)
def load_weather_ablation_df() -> pd.DataFrame:
    """Load weather realism ablation table across the 28-day holdout."""
    path = DEFAULT_CONFIG.reports_dir / "weather_ablation.csv"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def load_weather_ablation_json() -> dict[str, Any]:
    """Load weather realism ablation and physical fleet impact JSON."""
    path = DEFAULT_CONFIG.reports_dir / "weather_ablation.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_resource(show_spinner=False)
def get_api_client() -> MobilityAPIClient:
    """Return shared FastAPI client (HTTP when MOBILITY_API_BASE_URL is set, else ASGI)."""
    return MobilityAPIClient()


def get_api_health() -> dict[str, Any]:
    """Query backend health status and active DB dialect from FastAPI."""
    return get_api_client().get_health()


def get_api_models_df() -> pd.DataFrame:
    """Return registered models from FastAPI `/models` as a DataFrame."""
    payload = get_api_client().list_models()
    return pd.DataFrame(payload.get("models", []))


@st.cache_data(show_spinner=False, ttl=120)
def get_day_forecast_package(target_date: str, model_key: str) -> DayForecastPackage:
    """Request & hydrate a persisted 24-hour forecast package via FastAPI `/forecasts`."""
    payload = get_api_client().create_forecast(
        target_date=target_date,
        model_key=model_key,
        include_actuals=True,
    )
    return package_from_api_detail(payload)


def create_hypothetical_scenario(
    *,
    base_forecast_run_id: str,
    scenario_name: str,
    demand_multiplier: float,
    fleet_capacity: int,
    notes: str = "",
) -> dict[str, Any]:
    """Persist a hypothetical capacity planning stress test via FastAPI `/scenarios`."""
    return get_api_client().create_scenario(
        base_forecast_run_id=base_forecast_run_id,
        scenario_name=scenario_name,
        demand_multiplier=demand_multiplier,
        fleet_capacity=fleet_capacity,
        notes=notes,
    )


def list_persisted_forecasts(limit: int = 10) -> list[dict[str, Any]]:
    """List recent persisted forecast runs via FastAPI `/forecasts`."""
    payload = get_api_client().list_forecasts(limit=limit)
    return list(payload.get("items", []))


def list_persisted_scenarios(
    *, base_forecast_run_id: str | None = None, limit: int = 20
) -> list[dict[str, Any]]:
    """List persisted hypothetical planning scenarios via FastAPI `/scenarios`."""
    payload = get_api_client().list_scenarios(
        base_forecast_run_id=base_forecast_run_id, limit=limit
    )
    return list(payload.get("items", []))


@st.cache_data(show_spinner=False, ttl=120)
def run_forecast_perturbations(
    *,
    forecast_id: str,
    factor: str = "lag_168h",
    shift_pct: float = 25.0,
    target_hour: int | None = None,
    schedule_override: str = "keep",
) -> dict[str, Any]:
    """Execute live counterfactual perturbation validation via FastAPI `/forecasts/{id}/perturbations`."""
    return get_api_client().run_perturbations(
        forecast_id=forecast_id,
        factor=factor,
        shift_pct=shift_pct,
        target_hour=target_hour,
        schedule_override=schedule_override,
    )
