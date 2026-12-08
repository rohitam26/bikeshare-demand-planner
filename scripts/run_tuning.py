"""Chronological pre-test hyperparameter tuning for HistGBRForecaster."""

from __future__ import annotations

import json
import logging
from typing import Any

import pandas as pd

from mobility_demand.config import DEFAULT_CONFIG
from mobility_demand.data.loader import load_hourly_data
from mobility_demand.features.builder import FeatureConfig
from mobility_demand.forecasting.rolling_origin import run_rolling_day_ahead_evaluation
from mobility_demand.forecasting.splits import split_final_test_days
from mobility_demand.models.gradient_boosting import HistGBRForecaster

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def _record_run(
    *,
    exp_id: str,
    dimension: str,
    hypothesis: str,
    train_range: str,
    val_range: str,
    res: Any,
) -> dict[str, Any]:
    return {
        "experiment_id": exp_id,
        "dimension": dimension,
        "hypothesis": hypothesis,
        "parameters": json.dumps(res.model_config, sort_keys=True),
        "training_range": train_range,
        "validation_range": val_range,
        "val_mae": res.mae,
        "val_rmse": res.rmse,
        "val_bias": res.bias,
        "runtime_sec": res.total_wall_runtime_sec,
        "fit_runtime_sec": res.total_fit_runtime_sec,
        "inference_runtime_sec": res.total_inference_runtime_sec,
    }


def main() -> None:
    df = load_hourly_data()
    # Strictly lock away the final 28 days; tune ONLY on pre_test_df
    outer_split = split_final_test_days(df, test_days=DEFAULT_CONFIG.test_days)
    pre_test = outer_split.pre_test_df

    val_split = split_final_test_days(pre_test, test_days=28)
    val_dates = val_split.test_dates
    train_start = val_split.pre_test_df["timestamp"].min().strftime("%Y-%m-%d")
    train_end = val_split.pre_test_df["timestamp"].max().strftime("%Y-%m-%d")
    val_range = f"{val_dates[0]} to {val_dates[-1]}"
    train_range = f"{train_start} to {train_end} (rolling)"

    records: list[dict[str, Any]] = []

    # ------------------------------------------------------------------
    # Dimension 1: History length
    # ------------------------------------------------------------------
    history_candidates: list[tuple[str, int | None, str]] = [
        (
            "TUNE-H1",
            None,
            "Full expanding history maximizes sample size despite 2011->2012 growth.",
        ),
        (
            "TUNE-H2",
            365,
            "365-day window preserves full seasonal cycle while limiting stale 2011 drift.",
        ),
        ("TUNE-H3", 180, "180-day window adapts faster to 2012 demand scale."),
        ("TUNE-H4", 90, "90-day window prioritizes recent quarter dynamics."),
        (
            "TUNE-H5",
            28,
            "28-day window tests whether very short recent history underfits seasonality.",
        ),
    ]
    best_history: int | None = 365
    best_h_mae = float("inf")

    for exp_id, h_days, hyp in history_candidates:
        res = run_rolling_day_ahead_evaluation(
            pre_test,
            val_dates,
            lambda hd=h_days: HistGBRForecaster(
                history_days=hd,
                feature_config=FeatureConfig(),
                random_seed=DEFAULT_CONFIG.random_seed,
            ),
            experiment_id=exp_id,
            refit_each_day=True,
            refit_every_n_days=7,
        )
        rec = _record_run(
            exp_id=exp_id,
            dimension="history_length",
            hypothesis=hyp,
            train_range=train_range,
            val_range=val_range,
            res=res,
        )
        records.append(rec)
        logger.info(
            "%s (history_days=%s) -> MAE=%.3f, RMSE=%.3f, time=%.2fs",
            exp_id,
            h_days,
            res.mae,
            res.rmse,
            res.total_wall_runtime_sec,
        )
        if res.mae < best_h_mae:
            best_h_mae = res.mae
            best_history = h_days

    # ------------------------------------------------------------------
    # Dimension 2: Lag & rolling feature configuration
    # ------------------------------------------------------------------
    feature_candidates: list[tuple[str, FeatureConfig, str]] = [
        (
            "TUNE-F1",
            FeatureConfig(lags=(24, 168), include_rolling_stats=False),
            "Minimal daily+weekly lags (24h, 168h) without rolling stats.",
        ),
        (
            "TUNE-F2",
            FeatureConfig(lags=(24, 48, 168), include_rolling_stats=False),
            "Add 48h lag to capture two-day momentum.",
        ),
        (
            "TUNE-F3",
            FeatureConfig(lags=(24, 168, 336), include_rolling_stats=True),
            "Weekly lags (168h, 336h) plus origin-safe rolling averages/volatility.",
        ),
        (
            "TUNE-F4",
            FeatureConfig(lags=(24, 48, 72, 168, 336), include_rolling_stats=True),
            "Full multi-day + multi-week lag set with origin-safe rolling statistics.",
        ),
    ]
    best_f_cfg = FeatureConfig()
    best_f_mae = float("inf")

    for exp_id, f_cfg, hyp in feature_candidates:
        res = run_rolling_day_ahead_evaluation(
            pre_test,
            val_dates,
            lambda fc=f_cfg, hd=best_history: HistGBRForecaster(
                history_days=hd,
                feature_config=fc,
                random_seed=DEFAULT_CONFIG.random_seed,
            ),
            experiment_id=exp_id,
            refit_each_day=True,
            refit_every_n_days=7,
        )
        rec = _record_run(
            exp_id=exp_id,
            dimension="lag_configuration",
            hypothesis=hyp,
            train_range=train_range,
            val_range=val_range,
            res=res,
        )
        records.append(rec)
        logger.info(
            "%s (lags=%s, roll=%s) -> MAE=%.3f, RMSE=%.3f, time=%.2fs",
            exp_id,
            f_cfg.lags,
            f_cfg.include_rolling_stats,
            res.mae,
            res.rmse,
            res.total_wall_runtime_sec,
        )
        if res.mae < best_f_mae:
            best_f_mae = res.mae
            best_f_cfg = f_cfg

    # ------------------------------------------------------------------
    # Dimension 3: Tree complexity & regularization
    # ------------------------------------------------------------------
    complexity_candidates: list[tuple[str, dict[str, Any], str]] = [
        (
            "TUNE-C1",
            {
                "max_leaf_nodes": 15,
                "learning_rate": 0.05,
                "max_iter": 150,
                "min_samples_leaf": 30,
                "l2_regularization": 1.0,
            },
            "Simpler regularized trees reduce variance on late-autumn days.",
        ),
        (
            "TUNE-C2",
            {
                "max_leaf_nodes": 31,
                "learning_rate": 0.05,
                "max_iter": 200,
                "min_samples_leaf": 20,
                "l2_regularization": 0.1,
            },
            "Balanced default tree complexity.",
        ),
        (
            "TUNE-C3",
            {
                "max_leaf_nodes": 63,
                "learning_rate": 0.05,
                "max_iter": 300,
                "min_samples_leaf": 10,
                "l2_regularization": 0.1,
            },
            "Higher capacity trees capture finer hour-by-weekday interactions.",
        ),
        (
            "TUNE-C4",
            {
                "max_leaf_nodes": 31,
                "learning_rate": 0.10,
                "max_iter": 150,
                "min_samples_leaf": 20,
                "l2_regularization": 0.5,
            },
            "Higher learning rate with fewer trees speeds fitting.",
        ),
        (
            "TUNE-C5",
            {
                "max_leaf_nodes": 31,
                "learning_rate": 0.03,
                "max_iter": 350,
                "min_samples_leaf": 25,
                "l2_regularization": 1.0,
            },
            "Slower shrinkage with more boosting iterations improves generalization.",
        ),
    ]
    best_c_params: dict[str, Any] = complexity_candidates[1][1]
    best_c_mae = float("inf")
    best_exp_id = ""

    for exp_id, c_params, hyp in complexity_candidates:
        res = run_rolling_day_ahead_evaluation(
            pre_test,
            val_dates,
            lambda cp=c_params, fc=best_f_cfg, hd=best_history: HistGBRForecaster(
                history_days=hd,
                feature_config=fc,
                random_seed=DEFAULT_CONFIG.random_seed,
                **cp,
            ),
            experiment_id=exp_id,
            refit_each_day=True,
            refit_every_n_days=7,
        )
        rec = _record_run(
            exp_id=exp_id,
            dimension="tree_complexity",
            hypothesis=hyp,
            train_range=train_range,
            val_range=val_range,
            res=res,
        )
        records.append(rec)
        logger.info(
            "%s -> MAE=%.3f, RMSE=%.3f, time=%.2fs",
            exp_id,
            res.mae,
            res.rmse,
            res.total_wall_runtime_sec,
        )
        if res.mae < best_c_mae:
            best_c_mae = res.mae
            best_c_params = c_params
            best_exp_id = exp_id

    # ------------------------------------------------------------------
    # Dimension 4: Causal recency sample weighting & regularization refinement
    # ------------------------------------------------------------------
    recency_candidates: list[tuple[str, dict[str, Any], str]] = [
        (
            "TUNE-R1",
            {
                **best_c_params,
                "max_bins": 255,
                "recency_half_life_days": None,
            },
            "Unweighted baseline from Dimension 3 tree complexity selection.",
        ),
        (
            "TUNE-R2",
            {
                **best_c_params,
                "max_bins": 255,
                "recency_half_life_days": 120.0,
            },
            "Causal exponential recency weighting (120d half-life) reduces spring/summer bias drift.",
        ),
        (
            "TUNE-R3",
            {
                "max_leaf_nodes": 45,
                "learning_rate": 0.09,
                "max_iter": 130,
                "min_samples_leaf": 15,
                "l2_regularization": 1.0,
                "max_bins": 128,
                "recency_half_life_days": 120.0,
            },
            "120d causal recency + finer peak leaves (45) and 128 bins for sharp commute spikes.",
        ),
        (
            "TUNE-R4",
            {
                "max_leaf_nodes": 45,
                "learning_rate": 0.07,
                "max_iter": 160,
                "min_samples_leaf": 15,
                "l2_regularization": 1.0,
                "max_bins": 128,
                "recency_half_life_days": 120.0,
            },
            "120d causal recency with smoother 0.07 shrinkage over 160 iterations (<70s 28d CPU).",
        ),
        (
            "TUNE-R5",
            {
                "max_leaf_nodes": 45,
                "learning_rate": 0.07,
                "max_iter": 160,
                "min_samples_leaf": 15,
                "l2_regularization": 1.0,
                "max_bins": 128,
                "recency_half_life_days": 150.0,
            },
            "Slower 150d causal decay sensitivity check.",
        ),
    ]
    best_r_params: dict[str, Any] = recency_candidates[0][1]
    best_r_mae = best_c_mae
    best_r_exp_id = best_exp_id

    for exp_id, r_params, hyp in recency_candidates:
        res = run_rolling_day_ahead_evaluation(
            pre_test,
            val_dates,
            lambda rp=r_params, fc=best_f_cfg, hd=best_history: HistGBRForecaster(
                history_days=hd,
                feature_config=fc,
                random_seed=DEFAULT_CONFIG.random_seed,
                **rp,
            ),
            experiment_id=exp_id,
            refit_each_day=True,
            refit_every_n_days=7,
        )
        rec = _record_run(
            exp_id=exp_id,
            dimension="recency_and_regularization",
            hypothesis=hyp,
            train_range=train_range,
            val_range=val_range,
            res=res,
        )
        records.append(rec)
        logger.info(
            "%s -> MAE=%.3f, RMSE=%.3f, time=%.2fs",
            exp_id,
            res.mae,
            res.rmse,
            res.total_wall_runtime_sec,
        )
        if res.mae < best_r_mae:
            best_r_mae = res.mae
            best_r_params = r_params
            best_r_exp_id = exp_id

    out_dir = DEFAULT_CONFIG.experiments_results_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    tuning_df = pd.DataFrame(records)
    tuning_df.to_csv(out_dir / "tuning_experiments.csv", index=False)

    summary = {
        "validation_range": val_range,
        "final_test_range_untouched": f"{outer_split.test_dates[0]} to {outer_split.test_dates[-1]}",
        "selected_experiment_id": best_r_exp_id,
        "selected_history_days": best_history,
        "selected_feature_config": {
            "lags": list(best_f_cfg.lags),
            "include_rolling_stats": best_f_cfg.include_rolling_stats,
            "include_cyclic_calendar": best_f_cfg.include_cyclic_calendar,
        },
        "selected_model_params": best_r_params,
        "best_validation_mae": best_r_mae,
        "total_runs": len(records),
    }
    (out_dir / "tuning_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
