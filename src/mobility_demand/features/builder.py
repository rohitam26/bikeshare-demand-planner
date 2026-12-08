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
    get_forecast_origin,
)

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
    Uses an incremental chronological state so runtime scales linearly in ``O(N)``
    while matching ``build_features`` numerically.
    Returns ``(X, y, metadata_df)`` where ``metadata_df`` holds ``timestamp`` and ``date``.
    """
    cfg = config or FeatureConfig()
    work = df[["timestamp", "cnt"]].copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"])
    work = work.sort_values("timestamp").reset_index(drop=True)
    work["date_str"] = work["timestamp"].dt.strftime("%Y-%m-%d")

    unique_dates = sorted(work["date_str"].unique())
    if len(unique_dates) <= min_history_days:
        raise ValueError(
            f"Need more than {min_history_days} days to build training features; got {len(unique_dates)}."
        )

    # Pre-index observed counts on a dense 1-hour grid (NaN for missing UCI gaps)
    # and advance a causal cutoff pointer chronologically so no future hour is ever read.
    min_ts = work["timestamp"].min()
    max_ts = work["timestamp"].max()
    total_hours = int((max_ts - min_ts).total_seconds() // 3600) + 1
    grid = np.full(total_hours, np.nan, dtype=float)
    row_offsets = ((work["timestamp"] - min_ts).dt.total_seconds() // 3600).to_numpy(dtype=int)
    row_cnts = work["cnt"].to_numpy(dtype=float)

    def _ts_idx(ts: pd.Timestamp) -> int:
        return int((ts - min_ts).total_seconds() // 3600)

    # Incremental history accumulators strictly <= current forecast_origin
    hour_lists: list[list[float]] = [[] for _ in range(24)]
    all_hist_vals: list[float] = []
    date_groups = {d: grp for d, grp in work.groupby("date_str", sort=False)}

    # Populate initial min_history_days into causal history state
    for d in unique_dates[:min_history_days]:
        grp = date_groups[d]
        for ts, val in zip(grp["timestamp"], grp["cnt"], strict=True):
            val_f = float(val)
            grid[_ts_idx(ts)] = val_f
            hour_lists[ts.hour].append(val_f)
            all_hist_vals.append(val_f)

    # Pre-compute calendar features once across all target rows
    target_mask = work["date_str"].isin(unique_dates[min_history_days:])
    target_work = work.loc[target_mask].reset_index(drop=True)
    all_cal_df = build_known_calendar_frame(
        pd.DatetimeIndex(target_work["timestamp"]),
        holiday_dates=holiday_dates,
    )

    n_target = len(target_work)
    feat_arrays: dict[str, np.ndarray] = {}
    for col in BASE_CALENDAR_COLUMNS:
        feat_arrays[col] = all_cal_df[col].to_numpy(dtype=float)
    if cfg.include_cyclic_calendar:
        for col in CYCLIC_CALENDAR_COLUMNS:
            feat_arrays[col] = all_cal_df[col].to_numpy(dtype=float)

    for lag in cfg.lags:
        feat_arrays[f"lag_{lag}h"] = np.empty(n_target, dtype=float)
    if cfg.include_rolling_stats:
        for col in ROLLING_FEATURE_COLUMNS:
            feat_arrays[col] = np.empty(n_target, dtype=float)

    meta_origins: list[pd.Timestamp] = []
    cursor = 0

    for date_str in unique_dates[min_history_days:]:
        origin = get_forecast_origin(date_str)
        origin_idx = _ts_idx(origin)
        grp = date_groups[date_str]
        n_day = len(grp)

        # Compute medians lazily only if a gap fallback is encountered
        overall_median: float | None = None
        hour_medians: dict[int, float] | None = None

        def _ensure_fallback(
            hour: int,
            *,
            hist_vals: list[float] = all_hist_vals,
            hr_lists: list[list[float]] = hour_lists,
        ) -> float:
            nonlocal overall_median, hour_medians
            if hour_medians is None:
                overall_arr = np.asarray(hist_vals, dtype=float)
                overall_median = float(np.median(overall_arr))
                hour_medians = {
                    h: float(np.median(vals)) if vals else overall_median
                    for h, vals in enumerate(hr_lists)
                }
            assert overall_median is not None
            return float(hour_medians.get(hour, overall_median))

        if cfg.include_rolling_stats:
            overall_mean = float(sum(all_hist_vals) / len(all_hist_vals)) if all_hist_vals else 0.0
            s_24 = max(0, origin_idx - 23)
            s_7d = max(0, origin_idx - 167)
            s_28d = max(0, origin_idx - 671)
            w_24h = grid[s_24 : origin_idx + 1]
            w_7d = grid[s_7d : origin_idx + 1]
            w_28d = grid[s_28d : origin_idx + 1]

            recent_7d_mean = _safe_mean(w_7d, overall_mean)
            recent_28d_mean = _safe_mean(w_28d, overall_mean)
            recent_24h_mean = _safe_mean(w_24h, recent_7d_mean)
            recent_24h_std = _safe_std(w_24h, fallback=0.0)
            recent_trend = recent_7d_mean - recent_28d_mean

            feat_arrays["recent_24h_mean"][cursor : cursor + n_day] = recent_24h_mean
            feat_arrays["recent_24h_std"][cursor : cursor + n_day] = recent_24h_std
            feat_arrays["recent_7d_mean"][cursor : cursor + n_day] = recent_7d_mean
            feat_arrays["recent_28d_mean"][cursor : cursor + n_day] = recent_28d_mean
            feat_arrays["recent_trend_7d_vs_28d"][cursor : cursor + n_day] = recent_trend

        for j, ts in enumerate(grp["timestamp"]):
            pos = cursor + j
            t_idx = _ts_idx(ts)
            for lag in cfg.lags:
                ref_idx = t_idx - lag
                if ref_idx > origin_idx:
                    raise LeakageError(f"Lag {lag}h for target {ts} resolves past origin {origin}.")
                val = grid[ref_idx] if 0 <= ref_idx <= origin_idx else np.nan
                if np.isnan(val):
                    r168 = t_idx - 168
                    val = grid[r168] if 0 <= r168 <= origin_idx else np.nan
                if np.isnan(val):
                    r336 = t_idx - 336
                    val = grid[r336] if 0 <= r336 <= origin_idx else np.nan
                if np.isnan(val):
                    val = _ensure_fallback(ts.hour)
                feat_arrays[f"lag_{lag}h"][pos] = float(val)

            if cfg.include_rolling_stats:
                week_vals = []
                for weeks_back in (1, 2, 3, 4):
                    w_idx = t_idx - 168 * weeks_back
                    if 0 <= w_idx <= origin_idx and not np.isnan(grid[w_idx]):
                        week_vals.append(grid[w_idx])
                arr = np.asarray(week_vals, dtype=float)
                feat_arrays["same_hour_rolling_mean_4w"][pos] = (
                    float(arr.mean()) if arr.size > 0 else _ensure_fallback(ts.hour)
                )
                feat_arrays["same_hour_rolling_std_4w"][pos] = _safe_std(arr, fallback=0.0)

        meta_origins.extend([origin] * n_day)
        cursor += n_day

        # Advance causal history ONLY after finishing target day predictions
        for ts, val in zip(grp["timestamp"], grp["cnt"], strict=True):
            val_f = float(val)
            grid[_ts_idx(ts)] = val_f
            hour_lists[ts.hour].append(val_f)
            all_hist_vals.append(val_f)

    # Unused variable check avoidance: row_offsets / row_cnts kept clear
    _ = (row_offsets, row_cnts)

    X = pd.DataFrame(feat_arrays, columns=cfg.feature_columns)
    y = target_work["cnt"].astype(float).reset_index(drop=True)
    meta = pd.DataFrame(
        {
            "timestamp": target_work["timestamp"].reset_index(drop=True),
            "date": target_work["date_str"].reset_index(drop=True),
            "forecast_origin": pd.Series(meta_origins),
        }
    )
    return X, y, meta
