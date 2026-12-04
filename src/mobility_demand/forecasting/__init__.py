"""Forecasting splits and rolling-origin evaluation utilities."""

from mobility_demand.forecasting.prediction_service import (
    DayForecastPackage,
    build_selectable_model,
    build_tuned_histgbr_from_summary,
    compute_peak_table_rows,
    create_forecast_package_for_day,
)
from mobility_demand.forecasting.rolling_origin import (
    RollingBacktestResult,
    run_rolling_day_ahead_evaluation,
)
from mobility_demand.forecasting.splits import (
    ChronologicalSplit,
    get_forecast_origin,
    get_target_day_timestamps,
    split_final_test_days,
)

__all__ = [
    "ChronologicalSplit",
    "DayForecastPackage",
    "RollingBacktestResult",
    "build_selectable_model",
    "build_tuned_histgbr_from_summary",
    "compute_peak_table_rows",
    "create_forecast_package_for_day",
    "get_forecast_origin",
    "get_target_day_timestamps",
    "run_rolling_day_ahead_evaluation",
    "split_final_test_days",
]
