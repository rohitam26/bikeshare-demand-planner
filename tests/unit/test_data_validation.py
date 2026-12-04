"""Unit tests for UCI Bike Sharing data loading and validation."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from mobility_demand.data.loader import load_hourly_data
from mobility_demand.data.validation import validate_hourly_dataframe


def _make_sample_df(hours: int = 48) -> pd.DataFrame:
    ts = pd.date_range("2012-01-01 00:00:00", periods=hours, freq="1h")
    return pd.DataFrame(
        {
            "instant": range(1, hours + 1),
            "dteday": ts.strftime("%Y-%m-%d"),
            "season": 1,
            "yr": 1,
            "mnth": 1,
            "hr": ts.hour,
            "holiday": 0,
            "weekday": (ts.day_of_week + 1) % 7,
            "workingday": (ts.day_of_week < 5).astype(int),
            "weathersit": 1,
            "temp": 0.3,
            "atemp": 0.3,
            "hum": 0.5,
            "windspeed": 0.2,
            "casual": 10,
            "registered": 40,
            "cnt": 50,
            "timestamp": ts,
        }
    )


def test_validate_valid_dataframe() -> None:
    df = _make_sample_df(48)
    report = validate_hourly_dataframe(df)
    assert report.passed is True
    assert report.row_count == 48
    assert report.missing_timestamp_count == 0
    assert report.negative_demand_rows == 0
    assert report.count_mismatch_rows == 0


def test_validate_detects_missing_timestamps_and_duplicates() -> None:
    df = _make_sample_df(48).drop(index=[5]).reset_index(drop=True)
    report = validate_hourly_dataframe(df)
    assert report.passed is True  # Missing timestamps are reported, not fatal if schema valid
    assert report.missing_timestamp_count == 1
    assert len(report.sample_missing_timestamps) == 1

    dup_df = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    dup_report = validate_hourly_dataframe(dup_df)
    assert dup_report.passed is False
    assert dup_report.duplicate_timestamps == 1


def test_validate_detects_negative_demand_and_invalid_categories() -> None:
    df = _make_sample_df(24)
    df.loc[0, "cnt"] = -5
    df.loc[1, "hr"] = 29
    report = validate_hourly_dataframe(df)
    assert report.passed is False
    assert report.negative_demand_rows == 1
    assert report.invalid_categories["hr"] == 1


def test_load_hourly_data_parses_timestamp_and_errors_on_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_hourly_data(tmp_path / "missing.csv")

    sample_csv = tmp_path / "hour.csv"
    _make_sample_df(24).drop(columns=["timestamp"]).to_csv(sample_csv, index=False)
    loaded = load_hourly_data(sample_csv)
    assert "timestamp" in loaded.columns
    assert loaded["timestamp"].is_monotonic_increasing
    assert len(loaded) == 24
