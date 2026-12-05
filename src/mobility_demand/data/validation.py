"""Schema, continuity, and integrity validation for the UCI Bike Sharing hourly dataset."""

from __future__ import annotations

from typing import Any

import pandas as pd
from pydantic import BaseModel, Field

EXPECTED_HOURLY_COLUMNS: tuple[str, ...] = (
    "instant",
    "dteday",
    "season",
    "yr",
    "mnth",
    "hr",
    "holiday",
    "weekday",
    "workingday",
    "weathersit",
    "temp",
    "atemp",
    "hum",
    "windspeed",
    "casual",
    "registered",
    "cnt",
)

ALLOWED_CATEGORY_RANGES: dict[str, set[int]] = {
    "season": {1, 2, 3, 4},
    "yr": {0, 1},
    "mnth": set(range(1, 13)),
    "hr": set(range(0, 24)),
    "holiday": {0, 1},
    "weekday": set(range(0, 7)),
    "workingday": {0, 1},
    "weathersit": {1, 2, 3, 4},
}


class DataValidationReport(BaseModel):
    """Structured validation report for the hourly bike-sharing dataset."""

    passed: bool
    row_count: int
    column_count: int
    date_start: str
    date_end: str
    missing_columns: list[str] = Field(default_factory=list)
    missing_values_by_column: dict[str, int] = Field(default_factory=dict)
    duplicate_rows: int
    duplicate_timestamps: int
    is_chronological: bool
    expected_hourly_steps: int
    missing_timestamp_count: int
    sample_missing_timestamps: list[str] = Field(default_factory=list)
    negative_demand_rows: int
    count_mismatch_rows: int
    invalid_categories: dict[str, int] = Field(default_factory=dict)
    target_summary: dict[str, float] = Field(default_factory=dict)
    notes: list[str] = Field(default_factory=list)


def validate_hourly_dataframe(df: pd.DataFrame) -> DataValidationReport:
    """Run deterministic structural, domain, and time-continuity checks on ``df``."""
    if df.empty:
        raise ValueError("Cannot validate an empty DataFrame.")

    missing_columns = [col for col in EXPECTED_HOURLY_COLUMNS if col not in df.columns]
    if "timestamp" not in df.columns:
        if "dteday" in df.columns and "hr" in df.columns:
            work = df.copy()
            work["timestamp"] = pd.to_datetime(work["dteday"]) + pd.to_timedelta(
                work["hr"], unit="h"
            )
        else:
            raise ValueError("DataFrame requires 'timestamp' or ('dteday', 'hr') columns.")
    else:
        work = df.copy()
        work["timestamp"] = pd.to_datetime(work["timestamp"])

    missing_values = {col: int(cnt) for col, cnt in work.isna().sum().items() if int(cnt) > 0}
    duplicate_rows = int(work.duplicated().sum())
    duplicate_timestamps = int(work["timestamp"].duplicated().sum())
    is_chronological = bool(work["timestamp"].is_monotonic_increasing)

    min_ts = work["timestamp"].min()
    max_ts = work["timestamp"].max()
    full_grid = pd.date_range(start=min_ts, end=max_ts, freq="1h")
    observed_ts = pd.DatetimeIndex(work["timestamp"].unique())
    missing_ts = full_grid.difference(observed_ts)

    negative_demand_rows = int((work["cnt"] < 0).sum()) if "cnt" in work.columns else 0
    if {"casual", "registered", "cnt"}.issubset(work.columns):
        count_mismatch_rows = int(((work["casual"] + work["registered"]) != work["cnt"]).sum())
    else:
        count_mismatch_rows = 0

    invalid_categories: dict[str, int] = {}
    for col, allowed in ALLOWED_CATEGORY_RANGES.items():
        if col in work.columns:
            invalid_cnt = int((~work[col].isin(allowed)).sum())
            if invalid_cnt > 0:
                invalid_categories[col] = invalid_cnt

    target_summary: dict[str, float] = {}
    if "cnt" in work.columns:
        desc: dict[str, Any] = work["cnt"].describe().to_dict()
        target_summary = {
            "min": float(desc["min"]),
            "q25": float(desc["25%"]),
            "median": float(desc["50%"]),
            "mean": float(desc["mean"]),
            "q75": float(desc["75%"]),
            "max": float(desc["max"]),
            "std": float(desc["std"]),
        }

    notes: list[str] = []
    if len(missing_ts) > 0:
        notes.append(
            f"Detected {len(missing_ts)} missing hourly timestamps across the span "
            "(documented historical gaps; missing rental counts are never fabricated)."
        )

    passed = (
        len(missing_columns) == 0
        and len(missing_values) == 0
        and duplicate_rows == 0
        and duplicate_timestamps == 0
        and is_chronological
        and negative_demand_rows == 0
        and count_mismatch_rows == 0
        and len(invalid_categories) == 0
    )

    return DataValidationReport(
        passed=passed,
        row_count=int(len(work)),
        column_count=int(len(work.columns)),
        date_start=min_ts.strftime("%Y-%m-%d %H:%M:%S"),
        date_end=max_ts.strftime("%Y-%m-%d %H:%M:%S"),
        missing_columns=missing_columns,
        missing_values_by_column=missing_values,
        duplicate_rows=duplicate_rows,
        duplicate_timestamps=duplicate_timestamps,
        is_chronological=is_chronological,
        expected_hourly_steps=int(len(full_grid)),
        missing_timestamp_count=int(len(missing_ts)),
        sample_missing_timestamps=[ts.strftime("%Y-%m-%d %H:%M:%S") for ts in missing_ts[:15]],
        negative_demand_rows=negative_demand_rows,
        count_mismatch_rows=count_mismatch_rows,
        invalid_categories=invalid_categories,
        target_summary=target_summary,
        notes=notes,
    )
