"""Forecasting models implementing a shared leakage-safe fit/predict contract."""

from mobility_demand.models.base import BaseForecaster, ForecastOutput
from mobility_demand.models.baseline import SeasonalNaiveBaseline
from mobility_demand.models.classical_forecaster import ClassicalMSTLArimaForecaster
from mobility_demand.models.gradient_boosting import HistGBRForecaster
from mobility_demand.models.registry import create_default_models

__all__ = [
    "BaseForecaster",
    "ClassicalMSTLArimaForecaster",
    "ForecastOutput",
    "HistGBRForecaster",
    "SeasonalNaiveBaseline",
    "create_default_models",
]
