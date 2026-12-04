"""Common forecasting interface and output contract for all demand models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ForecastOutput:
    """Standardized 24-hour forecast payload returned by every forecaster."""

    timestamps: pd.DatetimeIndex
    predictions: np.ndarray
    forecast_origin: pd.Timestamp
    model_name: str
    model_type: str
    model_version: str
    inference_runtime_sec: float
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_frame(self) -> pd.DataFrame:
        """Convert the forecast output into a tidy 24-row DataFrame."""
        return pd.DataFrame(
            {
                "forecast_date": self.timestamps.strftime("%Y-%m-%d"),
                "forecast_origin": self.forecast_origin,
                "target_timestamp": self.timestamps,
                "target_hour": self.timestamps.hour,
                "model_name": self.model_name,
                "model_version": self.model_version,
                "predicted_demand": np.asarray(self.predictions, dtype=float),
                "inference_runtime": self.inference_runtime_sec,
            }
        )


class BaseForecaster(ABC):
    """Abstract base class ensuring consistent fit/predict/config across models."""

    name: str
    model_type: str
    version: str = "1.0.0"

    @abstractmethod
    def fit(self, history: pd.DataFrame, forecast_origin: pd.Timestamp) -> BaseForecaster:
        """Fit model state strictly using observations ``<= forecast_origin``."""

    @abstractmethod
    def predict_day(
        self,
        history: pd.DataFrame,
        target_date: str | pd.Timestamp,
        forecast_origin: pd.Timestamp,
    ) -> ForecastOutput:
        """Predict all 24 hours of ``target_date`` using only information at ``forecast_origin``."""

    @abstractmethod
    def get_config(self) -> dict[str, Any]:
        """Return JSON-serializable model hyperparameters and configuration."""
