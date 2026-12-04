"""Model C: Classical multi-seasonal MSTL + ARIMA time-series forecaster."""

from __future__ import annotations

import time
import warnings
from typing import Any

import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.seasonal import MSTL

from mobility_demand.features.contract import LeakageError, assert_forecast_origin_integrity
from mobility_demand.forecasting.splits import get_target_day_timestamps
from mobility_demand.models.base import BaseForecaster, ForecastOutput


class ClassicalMSTLArimaForecaster(BaseForecaster):
    """Multi-seasonal classical time-series forecaster: MSTL(24, 168) + ARIMA.

    Decomposes strictly pre-origin hourly demand into daily (24h) and weekly (168h)
    seasonal components plus a deseasonalized trend+remainder component modeled via
    ARIMA(p, d, q). Forecasts 24 hours jointly from ``forecast_origin``.
    """

    name = "classical_mstl_arima"
    model_type = "Classical Time-Series"
    version = "1.0.0"

    def __init__(
        self,
        *,
        history_days: int = 56,
        arima_order: tuple[int, int, int] = (2, 0, 1),
        seasonal_periods: tuple[int, int] = (24, 168),
    ) -> None:
        if history_days < 21:
            raise ValueError("history_days must be >= 21 to identify weekly (168h) seasonality.")
        self.history_days = history_days
        self.arima_order = arima_order
        self.seasonal_periods = seasonal_periods

        self.fit_runtime_sec: float = 0.0
        self._fitted_origin: pd.Timestamp | None = None
        self._trend_arima_result: Any = None
        self._last_s24: np.ndarray | None = None
        self._last_s168: np.ndarray | None = None

    def _prepare_regular_series(self, history: pd.DataFrame, origin: pd.Timestamp) -> pd.Series:
        hist_ts = pd.to_datetime(history["timestamp"])
        if hist_ts.max() > origin:
            raise LeakageError(
                f"History contains observations at {hist_ts.max()} after forecast_origin {origin}."
            )

        series = pd.Series(
            history["cnt"].astype(float).to_numpy(),
            index=hist_ts,
        ).sort_index()
        # Deduplicate defensively if needed and project onto regular 1h grid ending at origin
        series = series[~series.index.duplicated(keep="last")]
        regular_index = pd.date_range(
            end=origin,
            periods=self.history_days * 24,
            freq="1h",
        )
        aligned = series.reindex(regular_index).ffill().bfill()
        return aligned

    def fit(
        self, history: pd.DataFrame, forecast_origin: pd.Timestamp
    ) -> ClassicalMSTLArimaForecaster:
        t0 = time.perf_counter()
        origin = pd.Timestamp(forecast_origin)
        if history.empty:
            raise ValueError("Historical DataFrame cannot be empty.")

        aligned = self._prepare_regular_series(history, origin)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mstl_res = MSTL(aligned, periods=list(self.seasonal_periods)).fit()
            deseasonalized = mstl_res.trend + mstl_res.resid
            arima_res = ARIMA(deseasonalized, order=self.arima_order).fit()

        p_day, p_week = self.seasonal_periods
        self._last_s24 = mstl_res.seasonal[f"seasonal_{p_day}"].iloc[-24:].to_numpy(dtype=float)
        self._last_s168 = (
            mstl_res.seasonal[f"seasonal_{p_week}"]
            .iloc[-p_week : -p_week + 24]
            .to_numpy(dtype=float)
        )
        self._trend_arima_result = arima_res
        self._fitted_origin = origin
        self.fit_runtime_sec = time.perf_counter() - t0
        return self

    def predict_day(
        self,
        history: pd.DataFrame,
        target_date: str | pd.Timestamp,
        forecast_origin: pd.Timestamp,
    ) -> ForecastOutput:
        if self._trend_arima_result is None or self._last_s24 is None or self._last_s168 is None:
            raise RuntimeError(
                "ClassicalMSTLArimaForecaster must be fitted before calling predict_day."
            )

        t0 = time.perf_counter()
        origin = pd.Timestamp(forecast_origin)
        target_ts = get_target_day_timestamps(target_date)
        provenance = assert_forecast_origin_integrity(history, target_ts, origin)

        if self._fitted_origin != origin:
            raise LeakageError(
                f"Model fitted at origin {self._fitted_origin} cannot predict for origin {origin} without refit."
            )

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            deseason_fc = self._trend_arima_result.forecast(steps=24).to_numpy(dtype=float)

        combined = deseason_fc + self._last_s24 + self._last_s168
        preds = np.clip(combined, 0.0, None)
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
                "deseasonalized_forecast": deseason_fc.tolist(),
                "daily_seasonal_component": self._last_s24.tolist(),
                "weekly_seasonal_component": self._last_s168.tolist(),
                "provenance": provenance,
                "fit_runtime_sec": self.fit_runtime_sec,
            },
        )

    def get_config(self) -> dict[str, Any]:
        return {
            "model_name": self.name,
            "model_type": self.model_type,
            "history_days": self.history_days,
            "arima_order": list(self.arima_order),
            "seasonal_periods": list(self.seasonal_periods),
        }
