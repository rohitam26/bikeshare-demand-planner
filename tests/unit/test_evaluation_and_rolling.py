"""Unit and integration tests for metrics and rolling day-ahead evaluation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mobility_demand.evaluation.metrics import compute_mae_rmse, compute_segmented_evaluation
from mobility_demand.forecasting.rolling_origin import run_rolling_day_ahead_evaluation
from mobility_demand.forecasting.splits import split_final_test_days
from mobility_demand.models import SeasonalNaiveBaseline


def _make_60_day_dataset() -> pd.DataFrame:
    ts = pd.date_range("2012-10-01 00:00:00", periods=60 * 24, freq="1h")
    cnt = 50.0 + (ts.hour * 10.0) + np.where(ts.day_of_week < 5, 25.0, 0.0)
    return pd.DataFrame(
        {
            "timestamp": ts,
            "dteday": ts.strftime("%Y-%m-%d"),
            "hr": ts.hour,
            "workingday": (ts.day_of_week < 5).astype(int),
            "holiday": 0,
            "cnt": cnt,
        }
    )


def test_compute_mae_rmse_known_values() -> None:
    y_true = np.array([10.0, 20.0, 30.0, np.nan])
    y_pred = np.array([12.0, 18.0, 33.0, 99.0])
    metrics = compute_mae_rmse(y_true, y_pred)
    # Errors: +2, -2, +3 -> abs: 2,2,3 -> MAE = 7/3; sq: 4,4,9 -> RMSE = sqrt(17/3)
    assert metrics["n_observations"] == 3
    assert metrics["mae"] == pytest.approx(7.0 / 3.0, abs=1e-4)
    assert metrics["rmse"] == pytest.approx(np.sqrt(17.0 / 3.0), abs=1e-4)


def test_rolling_28_day_evaluation_produces_24_per_day_and_complete_coverage() -> None:
    df = _make_60_day_dataset()
    split = split_final_test_days(df, test_days=28)

    result = run_rolling_day_ahead_evaluation(
        df,
        split.test_dates,
        lambda: SeasonalNaiveBaseline(),
        experiment_id="test_baseline_28d",
    )

    assert len(result.predictions_df) == 28 * 24
    assert result.n_predicted == 28 * 24
    assert result.n_observed == 28 * 24
    assert result.predictions_df["forecast_date"].nunique() == 28
    assert (result.predictions_df.groupby("forecast_date")["target_hour"].count() == 24).all()
    # Exact weekly pattern -> baseline MAE should be 0.0
    assert result.mae == pytest.approx(0.0)
    assert result.rmse == pytest.approx(0.0)

    seg = compute_segmented_evaluation(result.predictions_df, calendar_df=df)
    assert seg["overall"]["mae"] == pytest.approx(0.0)
    assert len(seg["by_hour"]) == 24
