"""Unified day-ahead forecasting, explanation, uncertainty, and advisor service."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from mobility_demand.config import DEFAULT_CONFIG
from mobility_demand.explainability import (
    DailyForecastExplanation,
    ExplanationValidationReport,
    generate_model_explanation,
    validate_histgbr_perturbations,
)
from mobility_demand.features.builder import FeatureConfig
from mobility_demand.forecasting.splits import get_forecast_origin
from mobility_demand.models import (
    BaseForecaster,
    ClassicalMSTLArimaForecaster,
    ForecastOutput,
    HistGBRForecaster,
    SeasonalNaiveBaseline,
)
from mobility_demand.recommendations import (
    OperationalRecommendation,
    generate_operational_recommendations,
)
from mobility_demand.uncertainty import DayReliabilityAssessment, ResidualCalibrator


@dataclass(frozen=True)
class DayForecastPackage:
    """Complete operational package for a single target date and selected model."""

    forecast: ForecastOutput
    explanation: DailyForecastExplanation
    reliability: DayReliabilityAssessment
    recommendation: OperationalRecommendation
    perturbation_validation: ExplanationValidationReport | None
    actual_hourly: dict[int, float]


def build_tuned_histgbr_from_summary(
    summary_path: Path | None = None,
    random_seed: int = DEFAULT_CONFIG.random_seed,
) -> HistGBRForecaster:
    """Instantiate ``HistGBRForecaster`` using parameters selected on pre-test validation."""
    path = summary_path or (DEFAULT_CONFIG.experiments_results_dir / "tuning_summary.json")
    if not path.exists():
        return HistGBRForecaster(random_seed=random_seed)

    data = json.loads(path.read_text(encoding="utf-8"))
    f_raw = data.get("selected_feature_config", {})
    f_cfg = FeatureConfig(
        lags=tuple(f_raw.get("lags", (24, 48, 72, 168, 336))),
        include_rolling_stats=bool(f_raw.get("include_rolling_stats", True)),
        include_cyclic_calendar=bool(f_raw.get("include_cyclic_calendar", True)),
    )
    m_params: dict[str, Any] = data.get("selected_model_params", {})
    raw_hl = m_params.get("recency_half_life_days")
    return HistGBRForecaster(
        feature_config=f_cfg,
        history_days=data.get("selected_history_days", 365),
        max_iter=int(m_params.get("max_iter", 200)),
        learning_rate=float(m_params.get("learning_rate", 0.05)),
        max_leaf_nodes=int(m_params.get("max_leaf_nodes", 31)),
        max_depth=m_params.get("max_depth"),
        min_samples_leaf=int(m_params.get("min_samples_leaf", 20)),
        l2_regularization=float(m_params.get("l2_regularization", 0.1)),
        max_bins=int(m_params.get("max_bins", 255)),
        recency_half_life_days=float(raw_hl) if raw_hl is not None else None,
        random_seed=random_seed,
    )


def create_forecast_package_for_day(
    *,
    full_df: pd.DataFrame,
    target_date: str | pd.Timestamp,
    model: BaseForecaster,
    calibrator: ResidualCalibrator,
    include_actuals: bool = True,
) -> DayForecastPackage:
    """Run strictly origin-isolated forecast, explanation, reliability, and advice for one day."""
    work = full_df.copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"])
    origin = get_forecast_origin(target_date)
    history = work[work["timestamp"] <= origin].copy()

    model.fit(history, origin)
    forecast = model.predict_day(history, target_date, origin)
    explanation = generate_model_explanation(model, forecast, history, target_date)
    reliability = calibrator.assess_target_day(
        history=history,
        target_date=target_date,
        forecast_origin=origin,
        predictions=forecast.predictions,
    )
    recommendation = generate_operational_recommendations(
        forecast.predictions, explanation, reliability
    )

    perturbation: ExplanationValidationReport | None = None
    if isinstance(model, HistGBRForecaster):
        perturbation = validate_histgbr_perturbations(
            model,
            forecast.metadata["features"],
            forecast.timestamps,
            history=history,
        )

    actual_hourly: dict[int, float] = {}
    if include_actuals:
        date_str = pd.Timestamp(target_date).strftime("%Y-%m-%d")
        day_rows = work[work["timestamp"].dt.strftime("%Y-%m-%d") == date_str]
        actual_hourly = {
            int(ts.hour): float(val)
            for ts, val in zip(day_rows["timestamp"], day_rows["cnt"], strict=True)
        }

    return DayForecastPackage(
        forecast=forecast,
        explanation=explanation,
        reliability=reliability,
        recommendation=recommendation,
        perturbation_validation=perturbation,
        actual_hourly=actual_hourly,
    )


def build_selectable_model(
    model_key: str, random_seed: int = DEFAULT_CONFIG.random_seed
) -> BaseForecaster:
    """Return an unfitted model instance for ``model_key``."""
    if model_key == SeasonalNaiveBaseline.name:
        return SeasonalNaiveBaseline()
    if model_key == HistGBRForecaster.name:
        return build_tuned_histgbr_from_summary(random_seed=random_seed)
    if model_key == ClassicalMSTLArimaForecaster.name:
        return ClassicalMSTLArimaForecaster()
    raise ValueError(f"Unknown model_key '{model_key}'.")


def compute_peak_table_rows(
    predictions: np.ndarray,
    timestamps: pd.DatetimeIndex,
    comparable_ref: dict[int, float] | None = None,
) -> list[dict[str, Any]]:
    """Format top-3 predicted peak hours for UI and reporting."""
    preds = np.asarray(predictions, dtype=float)
    top_idx = np.argsort(preds)[::-1][:3]
    rows: list[dict[str, Any]] = []
    for rank, idx in enumerate(top_idx, start=1):
        hr = int(timestamps[int(idx)].hour)
        val = float(preds[int(idx)])
        row: dict[str, Any] = {
            "Rank": rank,
            "Hour Window": f"{hr:02d}:00–{(hr + 1) % 24:02d}:00",
            "Predicted Rentals": round(val, 1),
        }
        if comparable_ref is not None:
            ref = float(comparable_ref.get(hr, 0.0))
            row["Comparable Reference"] = round(ref, 1)
            row["Delta vs. Reference"] = round(val - ref, 1)
        rows.append(row)
    return rows
