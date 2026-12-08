"""Reproducible 28-day untouched test evaluation across all three model families."""

from __future__ import annotations

import json
import logging
import time
from typing import Any

import joblib
import pandas as pd

from mobility_demand.config import DEFAULT_CONFIG
from mobility_demand.data.loader import load_hourly_data
from mobility_demand.evaluation.metrics import compute_segmented_evaluation
from mobility_demand.explainability import validate_histgbr_perturbations
from mobility_demand.forecasting.prediction_service import build_tuned_histgbr_from_summary
from mobility_demand.forecasting.rolling_origin import run_rolling_day_ahead_evaluation
from mobility_demand.forecasting.splits import get_forecast_origin, split_final_test_days
from mobility_demand.models import (
    ClassicalMSTLArimaForecaster,
    SeasonalNaiveBaseline,
)
from mobility_demand.uncertainty import ResidualCalibrator

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    overall_start = time.perf_counter()
    df = load_hourly_data()
    split = split_final_test_days(df, test_days=DEFAULT_CONFIG.test_days)
    test_dates = split.test_dates

    # 1. Fit pre-test ResidualCalibrators strictly on pre-test validation rolling predictions
    # for each selectable model family (so intervals and coverage react accurately per model).
    pre_val_split = split_final_test_days(split.pre_test_df, test_days=28)
    logger.info(
        "Calibrating uncertainty residuals strictly on pre-test validation (%s to %s) for all 3 models...",
        pre_val_split.test_dates[0],
        pre_val_split.test_dates[-1],
    )
    pre_cal_factories = {
        "seasonal_naive_weekly": (lambda: SeasonalNaiveBaseline(), 1),
        "hist_gradient_boosting": (
            lambda: build_tuned_histgbr_from_summary(random_seed=DEFAULT_CONFIG.random_seed),
            7,
        ),
        "classical_mstl_arima": (
            lambda: ClassicalMSTLArimaForecaster(history_days=56, arima_order=(2, 0, 1)),
            1,
        ),
    }
    calibrators_by_model: dict[str, ResidualCalibrator] = {}
    for m_key, (m_factory, m_stride) in pre_cal_factories.items():
        val_res = run_rolling_day_ahead_evaluation(
            split.pre_test_df,
            pre_val_split.test_dates,
            m_factory,
            experiment_id=f"pretest_calibration_{m_key}_28d",
            refit_each_day=True,
            refit_every_n_days=m_stride,
        )
        calibrators_by_model[m_key] = ResidualCalibrator.fit_from_validation_predictions(
            val_res.predictions_df
        )
        logger.info(
            "Pre-test calibrator %s -> in-cal 80%% cov=%.1f%%, global_mae=%.2f",
            m_key,
            calibrators_by_model[m_key].empirical_coverage_80 * 100.0,
            calibrators_by_model[m_key].global_mae,
        )
    calibrator = calibrators_by_model["hist_gradient_boosting"]

    # 2. Evaluate all three approaches on the untouched final 28-day test window
    evaluators = [
        (
            "EVAL_BASELINE_28D",
            lambda: SeasonalNaiveBaseline(),
            1,
            "Copies exact demand from t-168h; zero training, fails on holidays/shifts.",
        ),
        (
            "EVAL_HISTGBR_TUNED_28D",
            lambda: build_tuned_histgbr_from_summary(random_seed=DEFAULT_CONFIG.random_seed),
            1,
            "Tuned calendar + lag + rolling ML model; captures holiday/trend effects + TreeSHAP.",
        ),
        (
            "EVAL_CLASSICAL_MSTL_ARIMA_28D",
            lambda: ClassicalMSTLArimaForecaster(history_days=56, arima_order=(2, 0, 1)),
            1,
            "MSTL(24,168) + ARIMA(2,0,1); captures dual seasonality without explicit holidays.",
        ),
    ]

    comparison_rows: list[dict[str, Any]] = []
    segmented_reports: dict[str, Any] = {}
    all_pred_frames: list[pd.DataFrame] = []

    eval_artifacts_dir = DEFAULT_CONFIG.artifacts_dir / "evaluation"
    eval_artifacts_dir.mkdir(parents=True, exist_ok=True)

    for exp_id, factory, refit_stride, trade_off in evaluators:
        logger.info("Running 28-day rolling test evaluation: %s", exp_id)
        res = run_rolling_day_ahead_evaluation(
            df,
            test_dates,
            factory,
            experiment_id=exp_id,
            refit_each_day=True,
            refit_every_n_days=refit_stride,
        )
        seg = compute_segmented_evaluation(res.predictions_df, calendar_df=df)
        segmented_reports[res.model_name] = seg
        all_pred_frames.append(res.predictions_df)

        comparison_rows.append(
            {
                "model_name": res.model_name,
                "model_type": res.model_type,
                "mae": res.mae,
                "rmse": res.rmse,
                "bias": res.bias,
                "n_observed": res.n_observed,
                "n_predicted": res.n_predicted,
                "training_runtime_sec": res.total_fit_runtime_sec,
                "inference_runtime_sec": res.total_inference_runtime_sec,
                "total_evaluation_runtime_sec": res.total_wall_runtime_sec,
                "refit_every_n_days": refit_stride,
                "configuration": json.dumps(res.model_config, sort_keys=True),
                "trade_offs": trade_off,
                "selected_for_app": False,
            }
        )
        logger.info(
            "%s -> MAE=%.3f, RMSE=%.3f, wall=%.2fs",
            res.model_name,
            res.mae,
            res.rmse,
            res.total_wall_runtime_sec,
        )

    # Select operational model based on pre-test validation + operational trade-offs
    # (never retuning on test results; HistGBR was chosen via pre-test tuning)
    for row in comparison_rows:
        if row["model_name"] == "hist_gradient_boosting":
            row["selected_for_app"] = True

    comp_df = pd.DataFrame(comparison_rows).sort_values("mae").reset_index(drop=True)
    DEFAULT_CONFIG.reports_dir.mkdir(parents=True, exist_ok=True)
    comp_df.to_csv(DEFAULT_CONFIG.reports_dir / "model_comparison.csv", index=False)

    combined_preds = pd.concat(all_pred_frames, ignore_index=True)
    combined_preds.to_parquet(eval_artifacts_dir / "test_predictions_28d.parquet", index=False)
    joblib.dump(calibrator, eval_artifacts_dir / "pretest_residual_calibrator.joblib")

    cal_dir = eval_artifacts_dir / "calibrators"
    cal_dir.mkdir(parents=True, exist_ok=True)
    per_model_calibration: dict[str, dict[str, Any]] = {}
    for m_key, m_cal in calibrators_by_model.items():
        joblib.dump(m_cal, cal_dir / f"{m_key}.joblib")
        m_test_preds = combined_preds[combined_preds["model_name"] == m_key]
        m_oos = m_cal.evaluate_interval_coverage(m_test_preds)
        per_model_calibration[m_key] = {
            "calibration_rows": m_cal.calibration_rows,
            "pretest_coverage_80": m_cal.empirical_coverage_80,
            "global_mae": round(m_cal.global_mae, 4),
            "holdout_coverage_80": m_oos["empirical_coverage_80"],
            "holdout_mean_interval_width": m_oos["mean_interval_width"],
            "n_observed": m_oos["n_observed"],
        }

    out_of_sample_cov = {
        "empirical_coverage_80": per_model_calibration["hist_gradient_boosting"][
            "holdout_coverage_80"
        ],
        "mean_interval_width": per_model_calibration["hist_gradient_boosting"][
            "holdout_mean_interval_width"
        ],
    }

    # 3. Explanation perturbation validation across representative test days (normal + holiday)
    sample_dates = [test_dates[0], test_dates[10], "2012-12-25", test_dates[-1]]
    seen_dates = list(dict.fromkeys(sample_dates))
    perturbation_reports: list[dict[str, Any]] = []
    for d in seen_dates:
        origin = get_forecast_origin(d)
        hist = df[df["timestamp"] <= origin].copy()
        ml_model = build_tuned_histgbr_from_summary(random_seed=DEFAULT_CONFIG.random_seed).fit(
            hist, origin
        )
        fc = ml_model.predict_day(hist, d, origin)
        rep = validate_histgbr_perturbations(
            ml_model, fc.metadata["features"], fc.timestamps, history=hist
        )
        perturbation_reports.append(rep.model_dump())

    (DEFAULT_CONFIG.reports_dir / "explanation_validation.json").write_text(
        json.dumps(
            {
                "evaluated_dates": seen_dates,
                "reports": perturbation_reports,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    total_wall = round(time.perf_counter() - overall_start, 3)
    eval_summary = {
        "test_date_range": f"{test_dates[0]} to {test_dates[-1]}",
        "test_days": len(test_dates),
        "total_pipeline_wall_runtime_sec": total_wall,
        "under_10_min_cpu_budget": total_wall < 600.0,
        "pretest_calibration": {
            "validation_range": f"{pre_val_split.test_dates[0]} to {pre_val_split.test_dates[-1]}",
            "calibration_rows": calibrator.calibration_rows,
            "empirical_coverage_80": calibrator.empirical_coverage_80,
            "global_mae": round(calibrator.global_mae, 4),
            "out_of_sample_test_coverage_80": out_of_sample_cov["empirical_coverage_80"],
            "out_of_sample_mean_interval_width": out_of_sample_cov["mean_interval_width"],
        },
        "per_model_calibration": per_model_calibration,
        "model_comparison": comparison_rows,
        "segmented_evaluation": segmented_reports,
    }
    (DEFAULT_CONFIG.reports_dir / "evaluation_summary.json").write_text(
        json.dumps(eval_summary, indent=2), encoding="utf-8"
    )
    print(
        comp_df[
            [
                "model_name",
                "model_type",
                "mae",
                "rmse",
                "total_evaluation_runtime_sec",
                "selected_for_app",
            ]
        ]
    )
    print(f"Total pipeline wall runtime: {total_wall:.2f}s (budget < 600s: {total_wall < 600.0})")


if __name__ == "__main__":
    main()
