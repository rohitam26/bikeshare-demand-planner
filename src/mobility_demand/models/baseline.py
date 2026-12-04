"""Model A: Same-hour-last-week seasonal naive forecasting baseline."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd

from mobility_demand.features.contract import LeakageError, assert_forecast_origin_integrity
from mobility_demand.forecasting.splits import get_target_day_timestamps
from mobility_demand.models.base import BaseForecaster, ForecastOutput


class SeasonalNaiveBaseline(BaseForecaster):
    """Predicts each target hour ``t`` from observed demand at ``t - 168 hours``.

    If ``t - 168h`` is missing due to historical dataset gaps, applies a deterministic
    hierarchical fallback strictly prior to ``forecast_origin``:
    1) ``t - 336h`` (two weeks prior same hour)
    2) Same-hour historical median up to ``forecast_origin``
    3) Overall historical median up to ``forecast_origin``
    """

    name = "seasonal_naive_weekly"
    model_type = "Baseline"
    version = "1.0.0"

    def __init__(self, seasonal_lag_hours: int = 168) -> None:
        if seasonal_lag_hours < 24:
            raise LeakageError("seasonal_lag_hours must be >= 24 to prevent same-day leakage.")
        self.seasonal_lag_hours = seasonal_lag_hours
        self.fit_runtime_sec: float = 0.0
        self._fitted_origin: pd.Timestamp | None = None

    def fit(self, history: pd.DataFrame, forecast_origin: pd.Timestamp) -> SeasonalNaiveBaseline:
        t0 = time.perf_counter()
        origin = pd.Timestamp(forecast_origin)
        if history.empty:
            raise ValueError("Historical DataFrame cannot be empty.")
        max_ts = pd.to_datetime(history["timestamp"]).max()
        if max_ts > origin:
            raise LeakageError(
                f"History contains observations at {max_ts} after forecast_origin {origin}."
            )
        self._fitted_origin = origin
        self.fit_runtime_sec = time.perf_counter() - t0
        return self

    def predict_day(
        self,
        history: pd.DataFrame,
        target_date: str | pd.Timestamp,
        forecast_origin: pd.Timestamp,
    ) -> ForecastOutput:
        t0 = time.perf_counter()
        origin = pd.Timestamp(forecast_origin)
        target_ts = get_target_day_timestamps(target_date)
        provenance = assert_forecast_origin_integrity(history, target_ts, origin)

        hist_clean = history[["timestamp", "cnt"]].copy()
        hist_clean["timestamp"] = pd.to_datetime(hist_clean["timestamp"])
        demand_by_ts: dict[pd.Timestamp, float] = dict(
            zip(hist_clean["timestamp"], hist_clean["cnt"].astype(float), strict=True)
        )
        hour_medians: dict[int, float] = (
            hist_clean.assign(hr=hist_clean["timestamp"].dt.hour)
            .groupby("hr")["cnt"]
            .median()
            .astype(float)
            .to_dict()
        )
        overall_median = float(hist_clean["cnt"].median())

        preds = np.empty(len(target_ts), dtype=float)
        hour_records: list[dict[str, Any]] = []

        primary_delta = pd.Timedelta(hours=self.seasonal_lag_hours)
        secondary_delta = pd.Timedelta(hours=self.seasonal_lag_hours * 2)

        for idx, ts in enumerate(target_ts):
            ref_primary = ts - primary_delta
            if ref_primary > origin:
                raise LeakageError(
                    f"Reference timestamp {ref_primary} exceeds forecast_origin {origin}."
                )

            if ref_primary in demand_by_ts:
                val = demand_by_ts[ref_primary]
                ref_used = ref_primary
                source = "same_hour_last_week"
            elif (ts - secondary_delta) <= origin and (ts - secondary_delta) in demand_by_ts:
                ref_used = ts - secondary_delta
                val = demand_by_ts[ref_used]
                source = "same_hour_two_weeks_ago_fallback"
            elif ts.hour in hour_medians:
                ref_used = origin
                val = hour_medians[ts.hour]
                source = "same_hour_historical_median_fallback"
            else:
                ref_used = origin
                val = overall_median
                source = "overall_historical_median_fallback"

            clipped = max(0.0, float(val))
            preds[idx] = clipped
            hour_records.append(
                {
                    "target_timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
                    "hour": int(ts.hour),
                    "reference_timestamp": ref_used.strftime("%Y-%m-%d %H:%M:%S"),
                    "reference_value": clipped,
                    "source": source,
                }
            )

        runtime = time.perf_counter() - t0
        return ForecastOutput(
            timestamps=target_ts,
            predictions=preds,
            forecast_origin=origin,
            model_name=self.name,
            model_type=self.model_type,
            model_version=self.version,
            inference_runtime_sec=runtime,
            metadata={
                "hour_records": hour_records,
                "provenance": provenance,
                "fit_runtime_sec": self.fit_runtime_sec,
            },
        )

    def get_config(self) -> dict[str, Any]:
        return {
            "model_name": self.name,
            "model_type": self.model_type,
            "seasonal_lag_hours": self.seasonal_lag_hours,
        }
