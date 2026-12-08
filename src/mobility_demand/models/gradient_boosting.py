"""Model B: Feature-based HistGradientBoostingRegressor demand forecaster."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from mobility_demand.features.builder import FeatureConfig, build_features, build_training_dataset
from mobility_demand.features.contract import LeakageError, get_target_day_timestamps
from mobility_demand.models.base import BaseForecaster, ForecastOutput


class HistGBRForecaster(BaseForecaster):
    """Forecast-origin-aware ``HistGradientBoostingRegressor`` wrapper."""

    name = "hist_gradient_boosting"
    model_type = "Feature-Based ML"
    version = "1.0.0"

    def __init__(
        self,
        *,
        feature_config: FeatureConfig | None = None,
        history_days: int | None = 365,
        min_history_days: int = 14,
        max_iter: int = 200,
        learning_rate: float = 0.05,
        max_leaf_nodes: int = 31,
        max_depth: int | None = None,
        min_samples_leaf: int = 20,
        l2_regularization: float = 0.1,
        max_bins: int = 255,
        recency_half_life_days: float | None = None,
        random_seed: int = 42,
    ) -> None:
        self.feature_config = feature_config or FeatureConfig()
        self.history_days = history_days
        self.min_history_days = min_history_days
        self.max_iter = max_iter
        self.learning_rate = learning_rate
        self.max_leaf_nodes = max_leaf_nodes
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.l2_regularization = l2_regularization
        self.max_bins = max_bins
        self.recency_half_life_days = recency_half_life_days
        self.random_seed = random_seed

        self.estimator: HistGradientBoostingRegressor | None = None
        self.fit_runtime_sec: float = 0.0
        self.training_rows: int = 0
        self.training_background: pd.DataFrame | None = None
        self._fitted_origin: pd.Timestamp | None = None

    def fit(self, history: pd.DataFrame, forecast_origin: pd.Timestamp) -> HistGBRForecaster:
        t0 = time.perf_counter()
        origin = pd.Timestamp(forecast_origin)
        if history.empty:
            raise ValueError("Historical DataFrame cannot be empty.")

        hist_ts = pd.to_datetime(history["timestamp"])
        if hist_ts.max() > origin:
            raise LeakageError(
                f"History contains observations at {hist_ts.max()} after forecast_origin {origin}."
            )

        work = history.copy()
        work["timestamp"] = hist_ts
        work = work.sort_values("timestamp").reset_index(drop=True)

        # Keep extra lookback buffer before the training window so lag/rolling features
        # are well-defined for the earliest training target day.
        if self.history_days is not None:
            lookback_buffer_days = max(28, self.min_history_days)
            raw_cutoff = origin.normalize() - pd.Timedelta(
                days=self.history_days + lookback_buffer_days
            )
            work = work[work["timestamp"] >= raw_cutoff].reset_index(drop=True)

        X, y, meta = build_training_dataset(
            work,
            config=self.feature_config,
            min_history_days=self.min_history_days,
        )

        meta_fit = meta
        if self.history_days is not None:
            target_start = (origin.normalize() - pd.Timedelta(days=self.history_days - 1)).strftime(
                "%Y-%m-%d"
            )
            mask = meta["date"] >= target_start
            if mask.sum() > 0:
                X = X.loc[mask].reset_index(drop=True)
                y = y.loc[mask].reset_index(drop=True)
                meta_fit = meta.loc[mask].reset_index(drop=True)

        sample_weight: np.ndarray | None = None
        if self.recency_half_life_days is not None and float(self.recency_half_life_days) > 0:
            # Causal exponential decay computed strictly from pre-origin training timestamps <= origin
            days_ago = np.maximum(
                0.0,
                (origin.normalize() - pd.to_datetime(meta_fit["date"])).dt.days.to_numpy(
                    dtype=float
                ),
            )
            sample_weight = np.exp(-np.log(2.0) * days_ago / float(self.recency_half_life_days))

        model = HistGradientBoostingRegressor(
            loss="squared_error",
            learning_rate=self.learning_rate,
            max_iter=self.max_iter,
            max_leaf_nodes=self.max_leaf_nodes,
            max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf,
            l2_regularization=self.l2_regularization,
            max_bins=self.max_bins,
            random_state=self.random_seed,
        )
        model.fit(X, y, sample_weight=sample_weight)

        self.estimator = model
        self.training_rows = int(len(X))
        # Deterministic training-only background sample for SHAP / reference calculations
        bg_size = min(200, len(X))
        self.training_background = X.sample(n=bg_size, random_state=self.random_seed).reset_index(
            drop=True
        )
        self._fitted_origin = origin
        self.fit_runtime_sec = time.perf_counter() - t0
        return self

    def predict_day(
        self,
        history: pd.DataFrame,
        target_date: str | pd.Timestamp,
        forecast_origin: pd.Timestamp,
    ) -> ForecastOutput:
        if self.estimator is None:
            raise RuntimeError("HistGBRForecaster must be fitted before calling predict_day.")

        t0 = time.perf_counter()
        origin = pd.Timestamp(forecast_origin)
        target_ts = get_target_day_timestamps(target_date)
        built = build_features(
            history=history,
            target_timestamps=target_ts,
            forecast_origin=origin,
            config=self.feature_config,
        )
        raw_preds = self.estimator.predict(built.features)
        preds = np.clip(raw_preds, 0.0, None)
        runtime = time.perf_counter() - t0

        return ForecastOutput(
            timestamps=target_ts,
            predictions=preds,
            forecast_origin=origin,
            model_name=self.name,
            model_type=self.model_type,
            model_version=self.version,
            inference_runtime_sec=runtime,
            metadata={
                "features": built.features,
                "provenance": built.provenance,
                "fit_runtime_sec": self.fit_runtime_sec,
                "training_rows": self.training_rows,
            },
        )

    def get_config(self) -> dict[str, Any]:
        return {
            "model_name": self.name,
            "model_type": self.model_type,
            "history_days": self.history_days,
            "lags": list(self.feature_config.lags),
            "include_rolling_stats": self.feature_config.include_rolling_stats,
            "include_cyclic_calendar": self.feature_config.include_cyclic_calendar,
            "max_iter": self.max_iter,
            "learning_rate": self.learning_rate,
            "max_leaf_nodes": self.max_leaf_nodes,
            "max_depth": self.max_depth,
            "min_samples_leaf": self.min_samples_leaf,
            "l2_regularization": self.l2_regularization,
            "max_bins": self.max_bins,
            "recency_half_life_days": self.recency_half_life_days,
            "random_seed": self.random_seed,
        }
