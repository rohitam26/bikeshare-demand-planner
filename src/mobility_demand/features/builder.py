"""Forecast-origin-aware feature builder guaranteeing zero target-day or weather leakage."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from mobility_demand.features.calendar import build_known_calendar_frame
from mobility_demand.features.contract import (
    ForecastOriginProvenance,
    LeakageError,
    assert_forecast_origin_integrity,
)
from mobility_demand.forecasting.splits import get_forecast_origin

SUPPORTED_LAGS: tuple[int, ...] = (24, 48, 72, 168, 336)

BASE_CALENDAR_COLUMNS: tuple[str, ...] = (
    "hr",
    "weekday",
    "mnth",
    "season",
    "yr",
    "day_of_year",
    "is_weekend",
    "holiday",
    "workingday",
)

CYCLIC_CALENDAR_COLUMNS: tuple[str, ...] = (
    "hr_sin",
    "hr_cos",
    "weekday_sin",
    "weekday_cos",
    "doy_sin",
    "doy_cos",
)

ROLLING_FEATURE_COLUMNS: tuple[str, ...] = (
    "same_hour_rolling_mean_4w",
    "same_hour_rolling_std_4w",
    "recent_24h_mean",
    "recent_24h_std",
    "recent_7d_mean",
    "recent_28d_mean",
    "recent_trend_7d_vs_28d",
)


@dataclass(frozen=True)
class FeatureConfig:
    """Configuration controlling which leakage-safe features are generated."""

    lags: tuple[int, ...] = (24, 48, 72, 168, 336)
    include_rolling_stats: bool = True
    include_cyclic_calendar: bool = True

    def __post_init__(self) -> None:
        for lag in self.lags:
            if lag < 24:
                raise LeakageError(
                    f"Lag {lag}h is < 24h and would leak target-day observations "
                    "into later hours from a single daily forecast origin."
                )

    @property
    def feature_columns(self) -> list[str]:
        cols = list(BASE_CALENDAR_COLUMNS)
        if self.include_cyclic_calendar:
            cols.extend(CYCLIC_CALENDAR_COLUMNS)
        cols.extend(f"lag_{lag}h" for lag in self.lags)
        if self.include_rolling_stats:
            cols.extend(ROLLING_FEATURE_COLUMNS)
        return cols


@dataclass(frozen=True)
class FeatureBuildResult:
    """Output of ``build_features`` including matrix, timestamps, and cutoff provenance."""

    timestamps: pd.DatetimeIndex
    features: pd.DataFrame
    provenance: ForecastOriginProvenance


def _safe_mean(values: np.ndarray, fallback: float) -> float:
    valid = values[~np.isnan(values)]
    if len(valid) == 0:
        return fallback
    return float(np.mean(valid))


def _safe_std(values: np.ndarray, fallback: float = 0.0) -> float:
    valid = values[~np.isnan(values)]
    if len(valid) < 2:
        return fallback
    return float(np.std(valid, ddof=0))


def build_features(
    history: pd.DataFrame,
    target_timestamps: pd.DatetimeIndex,
    forecast_origin: pd.Timestamp,
    config: FeatureConfig | None = None,
    holiday_dates: frozenset[str] | None = None,
) -> FeatureBuildResult:
    """Build forecast-time features strictly from ``history`` (``<= forecast_origin``).

    Observed target-day weather and target-day demand are structurally excluded.
    """
    cfg = config or FeatureConfig()
    origin = pd.Timestamp(forecast_origin)
    tgt_ts = pd.DatetimeIndex(pd.to_datetime(target_timestamps))
    provenance = assert_forecast_origin_integrity(history, tgt_ts, origin)

    # Index historical demand strictly by timestamp (no positional shifts)
    hist_sorted = history[["timestamp", "cnt"]].copy()
    hist_sorted["timestamp"] = pd.to_datetime(hist_sorted["timestamp"])
    hist_sorted = hist_sorted.sort_values("timestamp")
    demand_by_ts: dict[pd.Timestamp, float] = dict(
        zip(hist_sorted["timestamp"], hist_sorted["cnt"].astype(float), strict=True)
    )

    overall_median = float(hist_sorted["cnt"].median())
    overall_mean = float(hist_sorted["cnt"].mean())
    hour_medians: dict[int, float] = (
        hist_sorted.assign(hr=hist_sorted["timestamp"].dt.hour)
        .groupby("hr")["cnt"]
        .median()
        .astype(float)
        .to_dict()
    )

    # Origin-anchored trailing windows (all <= origin)
    w_24h = hist_sorted[hist_sorted["timestamp"] >= (origin - pd.Timedelta(hours=23))][
        "cnt"
    ].to_numpy(dtype=float)
    w_7d = hist_sorted[hist_sorted["timestamp"] >= (origin - pd.Timedelta(hours=167))][
        "cnt"
    ].to_numpy(dtype=float)
    w_28d = hist_sorted[hist_sorted["timestamp"] >= (origin - pd.Timedelta(hours=671))][
        "cnt"
    ].to_numpy(dtype=float)

    recent_7d_mean = _safe_mean(w_7d, overall_mean)
    recent_28d_mean = _safe_mean(w_28d, overall_mean)
    recent_24h_mean = _safe_mean(w_24h, recent_7d_mean)
    recent_24h_std = _safe_std(w_24h, fallback=0.0)
    recent_trend_7d_vs_28d = recent_7d_mean - recent_28d_mean

    calendar_df = build_known_calendar_frame(tgt_ts, holiday_dates=holiday_dates)
    feature_data: dict[str, np.ndarray] = {}

    for col in BASE_CALENDAR_COLUMNS:
        feature_data[col] = calendar_df[col].to_numpy(dtype=float)
    if cfg.include_cyclic_calendar:
        for col in CYCLIC_CALENDAR_COLUMNS:
            feature_data[col] = calendar_df[col].to_numpy(dtype=float)

    # Timestamp-indexed lags (verified <= origin)
    for lag in cfg.lags:
        lag_vals = np.empty(len(tgt_ts), dtype=float)
        delta = pd.Timedelta(hours=lag)
        for idx, ts in enumerate(tgt_ts):
            ref_ts = ts - delta
            if ref_ts > origin:
                raise LeakageError(
                    f"Lag {lag}h for target {ts} resolves to {ref_ts} > origin {origin}."
                )
            val = demand_by_ts.get(ref_ts)
            if val is None:
                # Hierarchical historical fallback strictly <= origin
                val = demand_by_ts.get(ts - pd.Timedelta(hours=168))
            if val is None:
                val = demand_by_ts.get(ts - pd.Timedelta(hours=336))
            if val is None:
                val = hour_medians.get(ts.hour, overall_median)
            lag_vals[idx] = float(val)
        feature_data[f"lag_{lag}h"] = lag_vals

    if cfg.include_rolling_stats:
        n_rows = len(tgt_ts)
        sh_mean = np.empty(n_rows, dtype=float)
        sh_std = np.empty(n_rows, dtype=float)
        for idx, ts in enumerate(tgt_ts):
            week_vals = []
            for weeks_back in (1, 2, 3, 4):
                ref_ts = ts - pd.Timedelta(hours=168 * weeks_back)
                if ref_ts <= origin and ref_ts in demand_by_ts:
                    week_vals.append(demand_by_ts[ref_ts])
            arr = np.array(week_vals, dtype=float)
            hr_fallback = hour_medians.get(ts.hour, overall_median)
            sh_mean[idx] = _safe_mean(arr, hr_fallback)
            sh_std[idx] = _safe_std(arr, fallback=0.0)

        feature_data["same_hour_rolling_mean_4w"] = sh_mean
        feature_data["same_hour_rolling_std_4w"] = sh_std
        feature_data["recent_24h_mean"] = np.full(n_rows, recent_24h_mean, dtype=float)
        feature_data["recent_24h_std"] = np.full(n_rows, recent_24h_std, dtype=float)
        feature_data["recent_7d_mean"] = np.full(n_rows, recent_7d_mean, dtype=float)
        feature_data["recent_28d_mean"] = np.full(n_rows, recent_28d_mean, dtype=float)
        feature_data["recent_trend_7d_vs_28d"] = np.full(
            n_rows, recent_trend_7d_vs_28d, dtype=float
        )

    features_df = pd.DataFrame(feature_data, columns=cfg.feature_columns)
    return FeatureBuildResult(
        timestamps=tgt_ts,
        features=features_df,
        provenance=provenance,
    )


def build_training_dataset(
    df: pd.DataFrame,
    config: FeatureConfig | None = None,
    min_history_days: int = 14,
    holiday_dates: frozenset[str] | None = None,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Construct a leakage-free supervised training matrix across historical days.

    Each target day ``D`` uses only rows strictly prior to ``get_forecast_origin(D)``.
    Returns ``(X, y, metadata_df)`` where ``metadata_df`` holds ``timestamp`` and ``date``.
    """
    cfg = config or FeatureConfig()
    work = df.copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"])
    work = work.sort_values("timestamp").reset_index(drop=True)
    work["date_str"] = work["timestamp"].dt.strftime("%Y-%m-%d")

    unique_dates = sorted(work["date_str"].unique())
    if len(unique_dates) <= min_history_days:
        raise ValueError(
            f"Need more than {min_history_days} days to build training features; got {len(unique_dates)}."
        )

    # Pre-index cumulative cutoff positions by sorted timestamp for O(N log N) slicing
    ts_ns = work["timestamp"].to_numpy()
    feature_frames: list[pd.DataFrame] = []
    targets: list[pd.Series] = []
    meta_frames: list[pd.DataFrame] = []

    for date_str in unique_dates[min_history_days:]:
        origin = get_forecast_origin(date_str)
        cutoff_idx = int(np.searchsorted(ts_ns, np.datetime64(origin), side="right"))
        if cutoff_idx == 0:
            continue
        history_slice = work.iloc[:cutoff_idx]
        day_rows = work[work["date_str"] == date_str]
        tgt_ts = pd.DatetimeIndex(day_rows["timestamp"])
        built = build_features(
            history=history_slice,
            target_timestamps=tgt_ts,
            forecast_origin=origin,
            config=cfg,
            holiday_dates=holiday_dates,
        )
        feature_frames.append(built.features)
        targets.append(day_rows["cnt"].reset_index(drop=True).astype(float))
        meta_frames.append(
            pd.DataFrame(
                {
                    "timestamp": day_rows["timestamp"].reset_index(drop=True),
                    "date": date_str,
                    "forecast_origin": origin,
                }
            )
        )

    X = pd.concat(feature_frames, ignore_index=True)
    y = pd.concat(targets, ignore_index=True)
    meta = pd.concat(meta_frames, ignore_index=True)
    return X, y, meta
