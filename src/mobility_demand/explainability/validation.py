"""Counterfactual perturbation validation for model explanations."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from mobility_demand.features.contract import FORBIDDEN_TARGET_OBSERVED_COLUMNS, LeakageError
from mobility_demand.models.gradient_boosting import HistGBRForecaster


class PerturbationCheckResult(BaseModel):
    """Result of perturbing a single legitimate forecast-time feature."""

    check_name: str
    factor_key: str
    human_label: str
    target_timestamp: str
    original_value: float
    perturbed_value: float
    original_prediction: float
    new_prediction: float
    prediction_delta: float
    expected_direction: Literal["increase", "decrease"]
    observed_direction: Literal["increase", "decrease", "no_change"]
    passed: bool
    is_synthetic_combination: bool = False
    interpretation: str


class ExplanationValidationReport(BaseModel):
    """Summary of explanation perturbation validation checks."""

    forecast_date: str
    model_name: str
    total_checks: int
    passed_checks: int
    pass_rate: float
    results: list[PerturbationCheckResult] = Field(default_factory=list)


def validate_histgbr_perturbations(
    model: HistGBRForecaster,
    features_df: pd.DataFrame,
    timestamps: pd.DatetimeIndex,
    *,
    peak_row_idx: int | None = None,
) -> ExplanationValidationReport:
    """Verify that perturbing legitimate inputs moves predictions in the expected direction.

    Perturbs only forecast-origin-safe features (never observed weather or target demand):
    1. Increase/decrease ``lag_168h`` (same hour last week) within historical range.
    2. Increase/decrease ``recent_7d_mean`` (recent 7-day demand level).
    3. Toggle ``holiday`` / ``workingday`` calendar schedule for a working-day commute peak.
    4. Increase ``lag_24h`` (same hour yesterday) within realistic observed range.
    """
    if model.estimator is None:
        raise RuntimeError("HistGBRForecaster must be fitted before perturbation validation.")

    base_preds = np.clip(model.estimator.predict(features_df), 0.0, None)
    idx = int(np.argmax(base_preds)) if peak_row_idx is None else peak_row_idx
    ts_str = timestamps[idx].strftime("%Y-%m-%d %H:%M")
    base_row = features_df.iloc[[idx]].copy()
    orig_pred = float(base_preds[idx])

    results: list[PerturbationCheckResult] = []

    def _run_perturbation(
        *,
        check_name: str,
        factor_key: str,
        human_label: str,
        updates: dict[str, float],
        expected_direction: Literal["increase", "decrease"],
        is_synthetic: bool = False,
        interp_prefix: str = "",
    ) -> None:
        if factor_key in FORBIDDEN_TARGET_OBSERVED_COLUMNS:
            raise LeakageError(f"Cannot perturb forbidden column {factor_key}.")
        if factor_key not in base_row.columns:
            return

        mod_row = base_row.copy()
        orig_val = float(mod_row[factor_key].iloc[0])
        for col, new_v in updates.items():
            if col in mod_row.columns:
                mod_row[col] = float(new_v)
        pert_val = float(mod_row[factor_key].iloc[0])
        new_pred = float(np.clip(model.estimator.predict(mod_row)[0], 0.0, None))
        delta = new_pred - orig_pred

        if delta > 0.5:
            obs_dir: Literal["increase", "decrease", "no_change"] = "increase"
        elif delta < -0.5:
            obs_dir = "decrease"
        else:
            obs_dir = "no_change"

        passed = obs_dir == expected_direction
        results.append(
            PerturbationCheckResult(
                check_name=check_name,
                factor_key=factor_key,
                human_label=human_label,
                target_timestamp=ts_str,
                original_value=round(orig_val, 2),
                perturbed_value=round(pert_val, 2),
                original_prediction=round(orig_pred, 1),
                new_prediction=round(new_pred, 1),
                prediction_delta=round(delta, 1),
                expected_direction=expected_direction,
                observed_direction=obs_dir,
                passed=passed,
                is_synthetic_combination=is_synthetic,
                interpretation=(
                    f"{interp_prefix}Changing '{human_label}' from {orig_val:.1f} to "
                    f"{pert_val:.1f} shifted predicted demand by {delta:+.1f} rentals "
                    f"({orig_pred:.1f} -> {new_pred:.1f})."
                ),
            )
        )

    # 1. Higher historical same-hour-last-week demand -> prediction increases
    if "lag_168h" in base_row.columns:
        orig_168 = float(base_row["lag_168h"].iloc[0])
        high_168 = max(orig_168 * 1.35, orig_168 + 80.0)
        low_168 = max(5.0, orig_168 * 0.55)
        _run_perturbation(
            check_name="Weekly anchor uplift",
            factor_key="lag_168h",
            human_label="Demand at this hour during previous weeks",
            updates={"lag_168h": high_168},
            expected_direction="increase",
        )
        _run_perturbation(
            check_name="Weekly anchor drop",
            factor_key="lag_168h",
            human_label="Demand at this hour during previous weeks",
            updates={"lag_168h": low_168},
            expected_direction="decrease",
        )

    # 2. Recent 7-day demand level uplift -> prediction increases (isolated single feature)
    if "recent_7d_mean" in base_row.columns:
        orig_7d = float(base_row["recent_7d_mean"].iloc[0])
        _run_perturbation(
            check_name="Recent 7-day demand surge (isolated)",
            factor_key="recent_7d_mean",
            human_label="Demand observed during recent days (isolated)",
            updates={"recent_7d_mean": max(orig_7d * 1.30, orig_7d + 50.0)},
            expected_direction="increase",
        )

    # 2b. Coherent weekly group shift (matching grouped explanation factor)
    if {"lag_168h", "lag_336h", "same_hour_rolling_mean_4w"}.issubset(base_row.columns):
        _run_perturbation(
            check_name="Weekly history group uplift (coherent)",
            factor_key="lag_168h",
            human_label="Demand at this hour during previous weeks (group)",
            updates={
                "lag_168h": max(float(base_row["lag_168h"].iloc[0]) * 1.35, 100.0),
                "lag_336h": max(float(base_row["lag_336h"].iloc[0]) * 1.35, 100.0),
                "same_hour_rolling_mean_4w": max(
                    float(base_row["same_hour_rolling_mean_4w"].iloc[0]) * 1.35, 100.0
                ),
            },
            expected_direction="increase",
        )

    # 2c. Coherent recent-demand group shift (keeps recent_trend_7d_vs_28d consistent)
    if {
        "lag_24h",
        "recent_24h_mean",
        "recent_7d_mean",
        "recent_28d_mean",
        "recent_trend_7d_vs_28d",
    }.issubset(base_row.columns):
        new_7d = max(
            float(base_row["recent_7d_mean"].iloc[0]) * 1.30,
            float(base_row["recent_7d_mean"].iloc[0]) + 50.0,
        )
        orig_28d = float(base_row["recent_28d_mean"].iloc[0])
        _run_perturbation(
            check_name="Recent demand group uplift (coherent)",
            factor_key="recent_7d_mean",
            human_label="Demand observed during recent days (group)",
            updates={
                "lag_24h": max(
                    float(base_row["lag_24h"].iloc[0]) * 1.30,
                    float(base_row["lag_24h"].iloc[0]) + 50.0,
                ),
                "recent_24h_mean": max(
                    float(base_row["recent_24h_mean"].iloc[0]) * 1.30,
                    float(base_row["recent_24h_mean"].iloc[0]) + 50.0,
                ),
                "recent_7d_mean": new_7d,
                "recent_trend_7d_vs_28d": new_7d - orig_28d,
            },
            expected_direction="increase",
        )

    # 3. Yesterday same-hour demand drop -> prediction decreases
    if "lag_24h" in base_row.columns:
        orig_24 = float(base_row["lag_24h"].iloc[0])
        _run_perturbation(
            check_name="Yesterday same-hour drop",
            factor_key="lag_24h",
            human_label="Demand at this hour yesterday",
            updates={"lag_24h": max(2.0, orig_24 * 0.5)},
            expected_direction="decrease",
        )

    # 4. Calendar schedule test: switching a working day at commute hour to a public holiday
    if "holiday" in base_row.columns and "workingday" in base_row.columns:
        cur_hol = int(round(float(base_row["holiday"].iloc[0])))
        cur_wd = int(round(float(base_row["workingday"].iloc[0])))
        if cur_hol == 0 and cur_wd == 1 and int(timestamps[idx].hour) in (7, 8, 9, 17, 18, 19):
            _run_perturbation(
                check_name="Commute peak holiday schedule shift",
                factor_key="holiday",
                human_label="Public holiday schedule flag",
                updates={"holiday": 1.0, "workingday": 0.0},
                expected_direction="decrease",
                is_synthetic=True,
                interp_prefix="[Synthetic schedule counterfactual] ",
            )

    passed_count = sum(1 for r in results if r.passed)
    total = len(results)
    return ExplanationValidationReport(
        forecast_date=timestamps[0].strftime("%Y-%m-%d"),
        model_name=model.name,
        total_checks=total,
        passed_checks=passed_count,
        pass_rate=round(passed_count / total, 4) if total > 0 else 0.0,
        results=results,
    )
