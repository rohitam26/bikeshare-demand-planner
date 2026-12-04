"""Model factory and registry for selectable forecasting approaches."""

from __future__ import annotations

from mobility_demand.features.builder import FeatureConfig
from mobility_demand.models.base import BaseForecaster
from mobility_demand.models.baseline import SeasonalNaiveBaseline
from mobility_demand.models.classical_forecaster import ClassicalMSTLArimaForecaster
from mobility_demand.models.gradient_boosting import HistGBRForecaster


def create_default_models(random_seed: int = 42) -> dict[str, BaseForecaster]:
    """Instantiate default instances of the three core forecasting approaches."""
    return {
        SeasonalNaiveBaseline.name: SeasonalNaiveBaseline(),
        HistGBRForecaster.name: HistGBRForecaster(
            feature_config=FeatureConfig(),
            random_seed=random_seed,
        ),
        ClassicalMSTLArimaForecaster.name: ClassicalMSTLArimaForecaster(),
    }
