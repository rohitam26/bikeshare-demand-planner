"""Pre-test residual uncertainty calibration and forecast-time reliability signaling."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from mobility_demand.features.calendar import build_known_calendar_frame
from mobility_demand.features.contract import get_target_day_timestamps


class HourlyUncertaintyInterval(BaseModel):
    """Empirical residual interval around a point forecast."""

    hour: int
    lower_80: float
    upper_80: float
    expected_abs_error: float


class DayReliabilityAssessment(BaseModel):
    """Forecast-time-only reliability assessment and unusual-day warnings."""

    forecast_date: str
    forecast_origin: str
    reliability_level: str  # "Normal" | "Elevated Uncertainty" | "High Uncertainty"
    is_unusual_day: bool
    reasons: list[str] = Field(default_factory=list)
    operator_message: str
    calibration_empirical_coverage_80: float
    hourly_intervals: list[HourlyUncertaintyInterval] = Field(default_factory=list)


@dataclass(frozen=True)
class ResidualCalibrator:
    """Calibrates empirical 80% prediction intervals strictly from pre-test residuals."""

    q10_by_hour: dict[int, float]
    q90_by_hour: dict[int, float]
    mae_by_hour: dict[int, float]
    global_q10: float
    global_q90: float
    global_mae: float
    empirical_coverage_80: float
    calibration_rows: int

    @classmethod
    def fit_from_validation_predictions(
        cls, validation_predictions_df: pd.DataFrame
    ) -> ResidualCalibrator:
        """Fit hourly residual quantiles using strictly pre-test validation residuals."""
        eval_df = validation_predictions_df.dropna(subset=["actual_demand"]).copy()
        if eval_df.empty:
            raise ValueError("Validation predictions DataFrame has no observed residuals.")

        # residual = actual - predicted
        eval_df["residual"] = eval_df["actual_demand"] - eval_df["predicted_demand"]
        eval_df["abs_err"] = eval_df["residual"].abs()

        q10_by_hr: dict[int, float] = {}
        q90_by_hr: dict[int, float] = {}
        mae_by_hr: dict[int, float] = {}
        for hr, grp in eval_df.groupby("target_hour"):
            q10_by_hr[int(hr)] = float(np.quantile(grp["residual"], 0.10))
            q90_by_hr[int(hr)] = float(np.quantile(grp["residual"], 0.90))
            mae_by_hr[int(hr)] = float(grp["abs_err"].mean())

        global_q10 = float(np.quantile(eval_df["residual"], 0.10))
        global_q90 = float(np.quantile(eval_df["residual"], 0.90))
        global_mae = float(eval_df["abs_err"].mean())

        # Compute empirical in-sample calibration coverage cleanly for reporting transparency
        covered = []
        for _, row in eval_df.iterrows():
            hr = int(row["target_hour"])
            lo = max(0.0, float(row["predicted_demand"]) + q10_by_hr.get(hr, global_q10))
            hi = max(lo, float(row["predicted_demand"]) + q90_by_hr.get(hr, global_q90))
            covered.append(lo <= float(row["actual_demand"]) <= hi)

        return cls(
            q10_by_hour=q10_by_hr,
            q90_by_hour=q90_by_hr,
            mae_by_hour=mae_by_hr,
            global_q10=global_q10,
            global_q90=global_q90,
            global_mae=global_mae,
            empirical_coverage_80=round(float(np.mean(covered)), 4),
            calibration_rows=int(len(eval_df)),
        )

    def evaluate_interval_coverage(
        self, test_predictions_df: pd.DataFrame
    ) -> dict[str, float | int]:
        """Evaluate out-of-sample 80% interval empirical coverage and mean width."""
        eval_df = test_predictions_df.dropna(subset=["actual_demand"]).copy()
        if eval_df.empty:
            raise ValueError("Test predictions DataFrame has no observed actuals.")

        covered: list[bool] = []
        widths: list[float] = []
        for _, row in eval_df.iterrows():
            hr = int(row["target_hour"])
            pred = float(row["predicted_demand"])
            actual = float(row["actual_demand"])
            lo = max(0.0, pred + self.q10_by_hour.get(hr, self.global_q10))
            hi = max(lo, pred + self.q90_by_hour.get(hr, self.global_q90))
            covered.append(lo <= actual <= hi)
            widths.append(hi - lo)

        return {
            "n_observed": int(len(eval_df)),
            "empirical_coverage_80": round(float(np.mean(covered)), 4),
            "mean_interval_width": round(float(np.mean(widths)), 2),
        }

    def assess_target_day(
        self,
        *,
        history: pd.DataFrame,
        target_date: str | pd.Timestamp,
        forecast_origin: pd.Timestamp,
        predictions: np.ndarray,
    ) -> DayReliabilityAssessment:
        """Assess forecast reliability strictly from forecast-time-available signals.

        Never inspects target-day actual demand or target-day observed weather.
        """
        origin = pd.Timestamp(forecast_origin)
        hist = history.copy()
        hist["timestamp"] = pd.to_datetime(hist["timestamp"])
        hist = hist[hist["timestamp"] <= origin].copy()

        target_ts = get_target_day_timestamps(target_date)
        cal = build_known_calendar_frame(target_ts)
        is_holiday = int(cal["holiday"].iloc[0]) == 1
        target_wd = int(cal["weekday"].iloc[0])
        target_season = int(cal["season"].iloc[0])

        hist_cal = build_known_calendar_frame(pd.DatetimeIndex(hist["timestamp"]))
        hist = hist.reset_index(drop=True)
        hist["holiday_cal"] = hist_cal["holiday"]
        hist["weekday_cal"] = hist_cal["weekday"]
        hist["season_cal"] = hist_cal["season"]

        reasons: list[str] = []

        # 1. Public holiday check (sparse historical support + altered commuter behavior)
        if is_holiday:
            hol_days = int(hist[hist["holiday_cal"] == 1]["timestamp"].dt.date.nunique())
            reasons.append(
                f"Target date is a scheduled public holiday (only {hol_days} historical holiday days "
                "exist prior to forecast origin, and commuter patterns diverge sharply from normal weekdays)."
            )

        # 2. Rare calendar regime check (same season + weekday + holiday support)
        matching_days = int(
            hist[
                (hist["season_cal"] == target_season)
                & (hist["weekday_cal"] == target_wd)
                & (hist["holiday_cal"] == int(is_holiday))
            ]["timestamp"].dt.date.nunique()
        )
        if matching_days < 6 and not is_holiday:
            reasons.append(
                f"Limited seasonal calendar support: only {matching_days} comparable days in this "
                "season and day-of-week prior to forecast origin."
            )

        # 3. Elevated recent volatility check (last 7 days vs prior 60 days strictly <= origin)
        last_7d = hist[hist["timestamp"] >= origin - pd.Timedelta(days=7)]
        prior_60d = hist[hist["timestamp"] >= origin - pd.Timedelta(days=60)]
        if len(last_7d) >= 48 and len(prior_60d) >= 168:
            daily_7 = last_7d.groupby(last_7d["timestamp"].dt.date)["cnt"].sum()
            daily_60 = prior_60d.groupby(prior_60d["timestamp"].dt.date)["cnt"].sum()
            if len(daily_7) >= 3 and len(daily_60) >= 14:
                std_7 = float(daily_7.std(ddof=0))
                std_60 = float(daily_60.std(ddof=0))
                if std_60 > 0 and std_7 > 1.4 * std_60:
                    reasons.append(
                        "Recent seven-day daily demand volatility is substantially above the "
                        "trailing 60-day baseline prior to forecast origin."
                    )

        # 4. Historical demand outside typical range (e.g., yesterday was extreme)
        last_24h = hist[hist["timestamp"] >= origin - pd.Timedelta(hours=23)]
        if not last_24h.empty and len(prior_60d) >= 168:
            yest_total = float(last_24h["cnt"].sum())
            daily_60 = prior_60d.groupby(prior_60d["timestamp"].dt.date)["cnt"].sum()
            q10_day = float(np.quantile(daily_60, 0.10))
            q90_day = float(np.quantile(daily_60, 0.90))
            if yest_total < q10_day or yest_total > q90_day:
                reasons.append(
                    "Yesterday's observed demand fell outside the typical 10th–90th percentile "
                    "range of the past 60 days, increasing short-term uncertainty."
                )

        # Compute hourly empirical intervals
        intervals: list[HourlyUncertaintyInterval] = []
        for idx, ts in enumerate(target_ts):
            hr = int(ts.hour)
            pred_val = float(predictions[idx])
            lo = max(0.0, pred_val + self.q10_by_hour.get(hr, self.global_q10))
            hi = max(lo, pred_val + self.q90_by_hour.get(hr, self.global_q90))
            intervals.append(
                HourlyUncertaintyInterval(
                    hour=hr,
                    lower_80=round(lo, 1),
                    upper_80=round(hi, 1),
                    expected_abs_error=round(self.mae_by_hour.get(hr, self.global_mae), 1),
                )
            )

        if is_holiday or len(reasons) >= 2:
            level = "High Uncertainty"
        elif len(reasons) == 1:
            level = "Elevated Uncertainty"
        else:
            level = "Normal"

        if reasons:
            op_msg = (
                f"{level}: "
                + " ".join(reasons)
                + " Additionally, day-ahead forecasts do not incorporate unannounced target-day weather changes."
            )
        else:
            op_msg = (
                "Normal forecast conditions based on historical calendar support and recent stability. "
                "Note: day-ahead forecasts exclude target-day weather, so sudden storms may shift actual ridership."
            )

        return DayReliabilityAssessment(
            forecast_date=pd.Timestamp(target_date).strftime("%Y-%m-%d"),
            forecast_origin=origin.strftime("%Y-%m-%d %H:%M"),
            reliability_level=level,
            is_unusual_day=len(reasons) > 0,
            reasons=reasons,
            operator_message=op_msg,
            calibration_empirical_coverage_80=self.empirical_coverage_80,
            hourly_intervals=intervals,
        )
