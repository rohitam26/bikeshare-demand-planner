"""Leakage-safe calendar and historical demand feature engineering."""

from mobility_demand.features.builder import (
    BASE_CALENDAR_COLUMNS,
    CYCLIC_CALENDAR_COLUMNS,
    ROLLING_FEATURE_COLUMNS,
    FeatureBuildResult,
    FeatureConfig,
    build_features,
    build_training_dataset,
)
from mobility_demand.features.calendar import (
    KNOWN_US_HOLIDAYS_2011_2012,
    build_known_calendar_frame,
)
from mobility_demand.features.contract import (
    FEATURE_AVAILABILITY_CATALOG,
    FORBIDDEN_TARGET_OBSERVED_COLUMNS,
    FeatureAvailability,
    ForecastOriginProvenance,
    LeakageError,
    assert_forecast_origin_integrity,
)

__all__ = [
    "BASE_CALENDAR_COLUMNS",
    "CYCLIC_CALENDAR_COLUMNS",
    "FEATURE_AVAILABILITY_CATALOG",
    "FORBIDDEN_TARGET_OBSERVED_COLUMNS",
    "FeatureAvailability",
    "FeatureBuildResult",
    "FeatureConfig",
    "ForecastOriginProvenance",
    "KNOWN_US_HOLIDAYS_2011_2012",
    "LeakageError",
    "ROLLING_FEATURE_COLUMNS",
    "assert_forecast_origin_integrity",
    "build_features",
    "build_known_calendar_frame",
    "build_training_dataset",
]
