"""Phase 3.1, 3.2 & 4.1: Adversarial validation, residual segmentation, overfitting & outlier audit."""

from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from mobility_demand.config import DEFAULT_CONFIG
from mobility_demand.data.loader import load_hourly_data
from mobility_demand.evaluation.metrics import compute_mae_rmse
from mobility_demand.features.builder import FeatureConfig, build_training_dataset
from mobility_demand.forecasting.rolling_origin import run_rolling_day_ahead_evaluation
from mobility_demand.forecasting.splits import get_forecast_origin, split_final_test_days
from mobility_demand.models.gradient_boosting import HistGBRForecaster

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def _segment_residuals(df_eval: pd.DataFrame, group_col: str) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for key, grp in df_eval.groupby(group_col, observed=True):
        err = grp["predicted_demand"].to_numpy(float) - grp["actual_demand"].to_numpy(float)
        metrics = compute_mae_rmse(grp["actual_demand"], grp["predicted_demand"])
        out[str(key)] = {
            **metrics,
            "mean_residual_pred_minus_actual": round(float(np.mean(err)), 4),
            "median_residual_pred_minus_actual": round(float(np.median(err)), 4),
            "underprediction_rate": round(float(np.mean(err < 0)), 4),
            "overprediction_rate": round(float(np.mean(err > 0)), 4),
        }
    return out


def run_adversarial_validation(df: pd.DataFrame) -> dict[str, object]:
    """Classify pre-test vs. test observations using forecast-origin features only (no target)."""
    split = split_final_test_days(df, test_days=DEFAULT_CONFIG.test_days)
    test_start = split.test_dates[0]

    cfg = FeatureConfig(lags=(24, 168, 336), include_rolling_stats=True)
    X_all, _, meta = build_training_dataset(df, config=cfg, min_history_days=14)
    y_adv = (meta["date"] >= test_start).astype(int).to_numpy()

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=DEFAULT_CONFIG.random_seed)
    oof_probs = np.zeros(len(X_all), dtype=float)
    importances = np.zeros(X_all.shape[1], dtype=float)

    for tr_idx, va_idx in cv.split(X_all, y_adv):
        clf = HistGradientBoostingClassifier(
            max_iter=100,
            max_leaf_nodes=31,
            random_state=DEFAULT_CONFIG.random_seed,
        )
        clf.fit(X_all.iloc[tr_idx], y_adv[tr_idx])
        oof_probs[va_idx] = clf.predict_proba(X_all.iloc[va_idx])[:, 1]
        perm = permutation_importance(
            clf,
            X_all.iloc[va_idx],
            y_adv[va_idx],
            n_repeats=5,
            scoring="roc_auc",
            random_state=DEFAULT_CONFIG.random_seed,
        )
        importances += perm.importances_mean / 5.0

    auc = float(roc_auc_score(y_adv, oof_probs))
    feat_imp = sorted(
        [
            {"feature": col, "permutation_auc_drop": round(float(imp), 5)}
            for col, imp in zip(X_all.columns, importances, strict=True)
        ],
        key=lambda r: r["permutation_auc_drop"],
        reverse=True,
    )

    # Diagnostic covariate shift summary (pre-test vs test, excluding target labels)
    pre_raw = split.pre_test_df
    tst_raw = split.test_df
    shift_stats = {
        col: {
            "pre_test_mean": round(float(pre_raw[col].mean()), 4),
            "test_mean": round(float(tst_raw[col].mean()), 4),
            "pre_test_std": round(float(pre_raw[col].std()), 4),
            "test_std": round(float(tst_raw[col].std()), 4),
        }
        for col in ("temp", "atemp", "hum", "windspeed", "weathersit")
    }

    return {
        "n_pre_test_samples": int((y_adv == 0).sum()),
        "n_test_samples": int((y_adv == 1).sum()),
        "cv_5fold_roc_auc": round(auc, 5),
        "top_10_distinguishing_features": feat_imp[:10],
        "observed_weather_covariate_shift": shift_stats,
        "limitation_note": (
            "In chronological time-series, high ROC-AUC (~1.0) is expected because calendar "
            "attributes (day_of_year, mnth, yr) and seasonal winter lag regimes uniquely identify "
            "December vs. earlier months. Features should NOT be dropped solely due to temporal shift."
        ),
    }


def run_residual_and_overfitting_analysis(df: pd.DataFrame) -> dict[str, object]:
    """Measure train-vs-validation gap and segment residuals across operational dimensions."""
    split = split_final_test_days(df, test_days=DEFAULT_CONFIG.test_days)
    pre_test = split.pre_test_df
    val_split = split_final_test_days(pre_test, test_days=28)

    summary_path = DEFAULT_CONFIG.experiments_results_dir / "tuning_summary.json"
    t_sum = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    f_raw = t_sum.get("selected_feature_config", {})
    tuned_cfg = FeatureConfig(
        lags=tuple(f_raw.get("lags", (24, 168, 336))),
        include_rolling_stats=bool(f_raw.get("include_rolling_stats", True)),
        include_cyclic_calendar=bool(f_raw.get("include_cyclic_calendar", True)),
    )
    m_raw = t_sum.get("selected_model_params", {})
    tuned_params = dict(
        feature_config=tuned_cfg,
        history_days=t_sum.get("selected_history_days", 365),
        max_iter=int(m_raw.get("max_iter", 160)),
        learning_rate=float(m_raw.get("learning_rate", 0.07)),
        max_leaf_nodes=int(m_raw.get("max_leaf_nodes", 45)),
        min_samples_leaf=int(m_raw.get("min_samples_leaf", 15)),
        l2_regularization=float(m_raw.get("l2_regularization", 1.0)),
        max_bins=int(m_raw.get("max_bins", 128)),
        recency_half_life_days=(
            float(m_raw["recency_half_life_days"])
            if m_raw.get("recency_half_life_days") is not None
            else None
        ),
        random_seed=DEFAULT_CONFIG.random_seed,
    )

    # 1. Train vs Validation overfitting check on pre-test window
    val_start_origin = get_forecast_origin(val_split.test_dates[0])
    train_hist = pre_test[pre_test["timestamp"] <= val_start_origin].copy()
    model = HistGBRForecaster(**tuned_params).fit(train_hist, val_start_origin)
    raw_cutoff = val_start_origin.normalize() - pd.Timedelta(days=365 + 28)
    train_window = train_hist[train_hist["timestamp"] >= raw_cutoff].copy()
    X_tr, y_tr, meta_tr = build_training_dataset(
        train_window, config=tuned_cfg, min_history_days=14
    )
    target_start = (val_start_origin.normalize() - pd.Timedelta(days=364)).strftime("%Y-%m-%d")
    mask_tr = meta_tr["date"] >= target_start
    X_tr, y_tr = X_tr.loc[mask_tr], y_tr.loc[mask_tr]
    tr_preds = np.clip(model.estimator.predict(X_tr), 0.0, None)
    train_metrics = compute_mae_rmse(y_tr, tr_preds)

    val_res = run_rolling_day_ahead_evaluation(
        pre_test,
        val_split.test_dates,
        lambda: HistGBRForecaster(**tuned_params),
        experiment_id="OVERFIT_CHECK_VAL",
        refit_each_day=True,
        refit_every_n_days=7,
    )
    val_metrics = compute_mae_rmse(
        val_res.predictions_df["actual_demand"],
        val_res.predictions_df["predicted_demand"],
    )

    # 2. Detailed residual segmentation on stored 28-day test predictions (post-hoc diagnostic)
    preds_path = DEFAULT_CONFIG.artifacts_dir / "evaluation" / "test_predictions_28d.parquet"
    all_test_preds = pd.read_parquet(preds_path)
    ml_test = all_test_preds[all_test_preds["model_name"] == "hist_gradient_boosting"].copy()
    ml_test["target_timestamp"] = pd.to_datetime(ml_test["target_timestamp"])
    ml_test = ml_test.dropna(subset=["actual_demand"]).copy()

    raw_join = df[
        [
            "timestamp",
            "weekday",
            "workingday",
            "holiday",
            "weathersit",
            "temp",
            "hum",
            "windspeed",
        ]
    ].copy()
    merged = ml_test.merge(raw_join, left_on="target_timestamp", right_on="timestamp", how="left")
    merged["is_weekend"] = merged["weekday"].isin([0, 6]).astype(int)
    merged["forecast_horizon_hours"] = merged["target_hour"] + 1

    # Temperature & demand regime buckets defined cleanly for post-hoc diagnostics
    merged["temp_bucket"] = pd.cut(
        merged["temp"],
        bins=[-0.01, 0.25, 0.35, 0.45, 1.01],
        labels=["very_cold_<=0.25", "cold_0.25-0.35", "mild_0.35-0.45", "warm_>0.45"],
    )
    q25_pre = float(pre_test["cnt"].quantile(0.25))
    q75_pre = float(pre_test["cnt"].quantile(0.75))
    merged["demand_regime"] = np.where(
        merged["actual_demand"] >= q75_pre,
        "high_demand_>=q75",
        np.where(merged["actual_demand"] <= q25_pre, "low_demand_<=q25", "mid_demand"),
    )

    merged["abs_error"] = (merged["predicted_demand"] - merged["actual_demand"]).abs()
    top_errors = (
        merged.sort_values("abs_error", ascending=False)
        .head(10)[
            [
                "forecast_date",
                "target_hour",
                "predicted_demand",
                "actual_demand",
                "abs_error",
                "holiday",
                "workingday",
                "weathersit",
                "temp",
            ]
        ]
        .round(2)
        .to_dict("records")
    )

    return {
        "train_vs_validation_overfitting_check": {
            "in_sample_train_metrics": train_metrics,
            "chronological_validation_metrics": val_metrics,
            "mae_gap_val_minus_train": round(val_metrics["mae"] - train_metrics["mae"], 4),
            "rmse_gap_val_minus_train": round(val_metrics["rmse"] - train_metrics["rmse"], 4),
        },
        "test_residual_segments": {
            "by_hour": _segment_residuals(merged, "target_hour"),
            "by_horizon_hours": _segment_residuals(merged, "forecast_horizon_hours"),
            "by_weekend": _segment_residuals(merged, "is_weekend"),
            "by_workingday": _segment_residuals(merged, "workingday"),
            "by_holiday": _segment_residuals(merged, "holiday"),
            "by_observed_weathersit_posthoc": _segment_residuals(merged, "weathersit"),
            "by_observed_temp_bucket_posthoc": _segment_residuals(merged, "temp_bucket"),
            "by_demand_regime": _segment_residuals(merged, "demand_regime"),
        },
        "top_10_largest_test_errors": top_errors,
    }


def run_outlier_audit(df: pd.DataFrame) -> dict[str, object]:
    """Inspect extreme high- and low-demand observations to verify real-world validity."""
    top_high = (
        df.sort_values("cnt", ascending=False)
        .head(10)[["dteday", "hr", "workingday", "holiday", "season", "weathersit", "temp", "cnt"]]
        .to_dict("records")
    )
    daily_totals = df.groupby("dteday", as_index=False).agg(
        hours=("hr", "count"),
        total_cnt=("cnt", "sum"),
        max_weathersit=("weathersit", "max"),
        holiday=("holiday", "max"),
        workingday=("workingday", "max"),
    )
    lowest_days = daily_totals.sort_values("total_cnt", ascending=True).head(10).to_dict("records")
    return {
        "top_10_hourly_peaks": top_high,
        "bottom_10_daily_totals": lowest_days,
    }


def main() -> None:
    df = load_hourly_data()
    out_dir = DEFAULT_CONFIG.reports_dir / "advanced_experiments"
    out_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Running Phase 3.1 Adversarial Validation...")
    adv = run_adversarial_validation(df)
    (out_dir / "adversarial_validation.json").write_text(
        json.dumps(adv, indent=2), encoding="utf-8"
    )
    logger.info("Adversarial Validation 5-fold ROC-AUC = %.5f", adv["cv_5fold_roc_auc"])

    logger.info("Running Phase 3.2 Residual & Overfitting Analysis...")
    res = run_residual_and_overfitting_analysis(df)
    (out_dir / "residual_analysis.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    ov = res["train_vs_validation_overfitting_check"]
    logger.info(
        "Train MAE=%.2f vs Val MAE=%.2f (gap=%.2f)",
        ov["in_sample_train_metrics"]["mae"],
        ov["chronological_validation_metrics"]["mae"],
        ov["mae_gap_val_minus_train"],
    )

    logger.info("Running Phase 4.1 Outlier Audit...")
    outliers = run_outlier_audit(df)
    (out_dir / "data_quality_outliers.json").write_text(
        json.dumps(outliers, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
