"""Rolling day-ahead 24-hour evaluation engine strictly honoring forecast origins."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import pandas as pd

from mobility_demand.evaluation.metrics import compute_mae_rmse
from mobility_demand.features.contract import LeakageError
from mobility_demand.forecasting.splits import get_forecast_origin
from mobility_demand.models.base import BaseForecaster


@dataclass(frozen=True)
class RollingBacktestResult:
    """Complete output of a chronological rolling 24-hour-ahead evaluation."""

    model_name: str
    model_type: str
    experiment_id: str
    predictions_df: pd.DataFrame
    mae: float
    rmse: float
    bias: float
    n_observed: int
    n_predicted: int
    total_fit_runtime_sec: float
    total_inference_runtime_sec: float
    total_wall_runtime_sec: float
    model_config: dict[str, Any]


def run_rolling_day_ahead_evaluation(
    df: pd.DataFrame,
    target_dates: list[str],
    model_factory: Callable[[], BaseForecaster],
    *,
    experiment_id: str,
    refit_each_day: bool = True,
    refit_every_n_days: int = 1,
) -> RollingBacktestResult:
    """Evaluate a forecasting approach rolling day-by-day over ``target_dates``.

    For each date ``D`` in ``target_dates``:
    1. Establish ``forecast_origin = (D - 1 day) 23:00:00``.
    2. Slice historical data strictly ``timestamp <= forecast_origin``.
    3. Fit (according to ``refit_each_day`` / ``refit_every_n_days``) and predict all 24 hours of ``D``.
    4. Join actual observed demand only *after* predictions are produced.
    """
    if not target_dates:
        raise ValueError("target_dates cannot be empty.")
    if refit_every_n_days < 1:
        raise ValueError("refit_every_n_days must be >= 1.")

    work = df.copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"])
    work = work.sort_values("timestamp").reset_index(drop=True)
    actual_lookup = work.set_index("timestamp")["cnt"].astype(float)

    wall_start = time.perf_counter()
    total_fit_sec = 0.0
    total_infer_sec = 0.0
    day_frames: list[pd.DataFrame] = []
    fitted_model: BaseForecaster | None = None
    sample_config: dict[str, Any] = {}
    model_name = ""
    model_type = ""

    for day_idx, date_str in enumerate(sorted(target_dates)):
        origin = get_forecast_origin(date_str)
        history = work[work["timestamp"] <= origin].copy()
        if history.empty:
            raise ValueError(f"No historical rows exist prior to forecast_origin {origin}.")
        if history["timestamp"].max() > origin:
            raise LeakageError("History slice violated forecast_origin.")

        should_fit = fitted_model is None or (
            refit_each_day and (day_idx % refit_every_n_days == 0)
        )
        if should_fit:
            model = model_factory()
            t_fit = time.perf_counter()
            model.fit(history, origin)
            fit_sec = time.perf_counter() - t_fit
            total_fit_sec += fit_sec
            fitted_model = model
        else:
            fit_sec = 0.0
            model = fitted_model

        model_name = model.name
        model_type = model.model_type
        sample_config = model.get_config()

        forecast = model.predict_day(history, date_str, origin)
        total_infer_sec += forecast.inference_runtime_sec

        frame = forecast.to_frame()
        frame["actual_demand"] = [
            float(actual_lookup.loc[ts]) if ts in actual_lookup.index else float("nan")
            for ts in forecast.timestamps
        ]
        frame["model_configuration"] = json.dumps(sample_config, sort_keys=True)
        frame["experiment_id"] = experiment_id
        frame["fit_runtime"] = fit_sec
        frame["input_provenance"] = (
            f"history<=({origin.strftime('%Y-%m-%d %H:%M:%S')});rows={len(history)}"
        )
        day_frames.append(frame)

    wall_total = time.perf_counter() - wall_start
    all_preds = pd.concat(day_frames, ignore_index=True)
    metrics = compute_mae_rmse(all_preds["actual_demand"], all_preds["predicted_demand"])

    return RollingBacktestResult(
        model_name=model_name,
        model_type=model_type,
        experiment_id=experiment_id,
        predictions_df=all_preds,
        mae=metrics["mae"],
        rmse=metrics["rmse"],
        bias=metrics["bias"],
        n_observed=metrics["n_observations"],
        n_predicted=int(len(all_preds)),
        total_fit_runtime_sec=round(total_fit_sec, 4),
        total_inference_runtime_sec=round(total_infer_sec, 4),
        total_wall_runtime_sec=round(wall_total, 4),
        model_config=sample_config,
    )
