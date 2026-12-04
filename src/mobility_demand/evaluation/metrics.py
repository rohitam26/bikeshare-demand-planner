"""Evaluation metrics and segmented error analysis for hourly bike-share forecasts."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def compute_mae_rmse(
    y_true: np.ndarray | pd.Series, y_pred: np.ndarray | pd.Series
) -> dict[str, float]:
    """Compute MAE, RMSE, and mean bias on paired numeric observations."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    mask = ~np.isnan(yt) & ~np.isnan(yp)
    if mask.sum() == 0:
        raise ValueError("No valid paired observations available for metric calculation.")

    diff = yp[mask] - yt[mask]
    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff**2)))
    bias = float(np.mean(diff))
    return {
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "bias": round(bias, 4),
        "n_observations": int(mask.sum()),
    }


def compute_segmented_evaluation(
    predictions_df: pd.DataFrame,
    calendar_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Compute overall, daily-total, hour-of-day, day-type, peak, and holiday metrics."""
    work = predictions_df.copy()
    work["target_timestamp"] = pd.to_datetime(work["target_timestamp"])
    eval_df = work.dropna(subset=["actual_demand"]).copy()
    if eval_df.empty:
        raise ValueError("No rows with actual_demand available for evaluation.")

    overall = compute_mae_rmse(eval_df["actual_demand"], eval_df["predicted_demand"])

    # Daily total error (across observed hours per day)
    daily = eval_df.groupby("forecast_date", as_index=False)[
        ["actual_demand", "predicted_demand"]
    ].sum()
    daily["abs_error"] = (daily["predicted_demand"] - daily["actual_demand"]).abs()
    daily_metrics = compute_mae_rmse(daily["actual_demand"], daily["predicted_demand"])

    # Hour-of-day breakdown
    by_hour: dict[int, dict[str, float]] = {}
    for hr, grp in eval_df.groupby("target_hour"):
        by_hour[int(hr)] = compute_mae_rmse(grp["actual_demand"], grp["predicted_demand"])

    # Peak commuter hours (8, 17, 18) vs off-peak
    peak_mask = eval_df["target_hour"].isin([8, 17, 18])
    peak_metrics = (
        compute_mae_rmse(
            eval_df.loc[peak_mask, "actual_demand"],
            eval_df.loc[peak_mask, "predicted_demand"],
        )
        if peak_mask.any()
        else {}
    )

    worst_days = (
        daily.sort_values("abs_error", ascending=False)
        .head(5)
        .round({"actual_demand": 1, "predicted_demand": 1, "abs_error": 1})
        .to_dict("records")
    )

    result: dict[str, Any] = {
        "overall": overall,
        "daily_total": daily_metrics,
        "peak_hours_08_17_18": peak_metrics,
        "by_hour": by_hour,
        "worst_days": worst_days,
    }

    if calendar_df is not None and not calendar_df.empty:
        cal = calendar_df[["timestamp", "workingday", "holiday"]].copy()
        cal["timestamp"] = pd.to_datetime(cal["timestamp"])
        merged = eval_df.merge(cal, left_on="target_timestamp", right_on="timestamp", how="left")
        if "workingday" in merged.columns:
            wd1 = merged[merged["workingday"] == 1]
            wd0 = merged[merged["workingday"] == 0]
            result["workingday"] = (
                compute_mae_rmse(wd1["actual_demand"], wd1["predicted_demand"])
                if not wd1.empty
                else {}
            )
            result["non_workingday"] = (
                compute_mae_rmse(wd0["actual_demand"], wd0["predicted_demand"])
                if not wd0.empty
                else {}
            )
        if "holiday" in merged.columns:
            hol1 = merged[merged["holiday"] == 1]
            hol0 = merged[merged["holiday"] == 0]
            result["holiday"] = (
                compute_mae_rmse(hol1["actual_demand"], hol1["predicted_demand"])
                if not hol1.empty
                else {}
            )
            result["non_holiday"] = (
                compute_mae_rmse(hol0["actual_demand"], hol0["predicted_demand"])
                if not hol0.empty
                else {}
            )

    return result
