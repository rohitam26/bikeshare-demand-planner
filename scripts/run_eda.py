"""Exploratory data analysis for the UCI Bike Sharing hourly dataset."""

from __future__ import annotations

import json
import logging

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from mobility_demand.config import DEFAULT_CONFIG
from mobility_demand.data.loader import load_hourly_data

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

SEASON_NAMES = {1: "Winter (1)", 2: "Spring (2)", 3: "Summer (3)", 4: "Fall (4)"}
WEEKDAY_NAMES = {0: "Sun", 1: "Mon", 2: "Tue", 3: "Wed", 4: "Thu", 5: "Fri", 6: "Sat"}


def compute_eda_summary(df: pd.DataFrame) -> dict[str, object]:
    """Compute core time-series descriptive statistics and seasonality metrics."""
    ts_series = df.set_index("timestamp")["cnt"].asfreq("1h")
    lags = [1, 24, 48, 72, 168, 336]
    autocorr = {f"lag_{lag}h": round(float(ts_series.autocorr(lag=lag)), 4) for lag in lags}

    hourly_profile = df.groupby(["workingday", "hr"])["cnt"].mean().unstack(0)
    working_peaks = (
        hourly_profile[1].sort_values(ascending=False).head(3).round(2).to_dict()
        if 1 in hourly_profile.columns
        else {}
    )
    non_working_peaks = (
        hourly_profile[0].sort_values(ascending=False).head(3).round(2).to_dict()
        if 0 in hourly_profile.columns
        else {}
    )

    holiday_stats = (
        df.groupby("holiday")["cnt"]
        .agg(["count", "mean", "median", "std"])
        .round(2)
        .to_dict("index")
    )
    season_stats = (
        df.groupby("season")["cnt"]
        .agg(["count", "mean", "median", "std"])
        .round(2)
        .to_dict("index")
    )
    year_stats = (
        df.groupby("yr")["cnt"].agg(["count", "mean", "median", "std"]).round(2).to_dict("index")
    )

    daily_counts = df.groupby("dteday")["timestamp"].count()
    incomplete_days = daily_counts[daily_counts < 24]

    return {
        "total_rows": int(len(df)),
        "total_days": int(df["dteday"].nunique()),
        "incomplete_days_count": int(len(incomplete_days)),
        "incomplete_days_sample": {str(k): int(v) for k, v in incomplete_days.head(10).items()},
        "autocorrelation": autocorr,
        "workingday_top3_hours": {int(k): float(v) for k, v in working_peaks.items()},
        "non_workingday_top3_hours": {int(k): float(v) for k, v in non_working_peaks.items()},
        "holiday_stats": {str(k): v for k, v in holiday_stats.items()},
        "season_stats": {str(k): v for k, v in season_stats.items()},
        "year_stats": {str(k): v for k, v in year_stats.items()},
    }


def generate_eda_figures(df: pd.DataFrame) -> list[str]:
    """Generate focused EDA plots in ``reports/figures/``."""
    fig_dir = DEFAULT_CONFIG.figures_dir
    fig_dir.mkdir(parents=True, exist_ok=True)
    generated: list[str] = []

    # 1. Hourly profile: working day vs non-working day
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for flag, label, color in [
        (1, "Working day", "#1f77b4"),
        (0, "Weekend / Holiday", "#ff7f0e"),
    ]:
        subset = df[df["workingday"] == flag].groupby("hr")["cnt"]
        mean_vals = subset.mean()
        q25 = subset.quantile(0.25)
        q75 = subset.quantile(0.75)
        ax.plot(
            mean_vals.index, mean_vals.values, marker="o", linewidth=2, label=label, color=color
        )
        ax.fill_between(mean_vals.index, q25.values, q75.values, alpha=0.15, color=color)
    ax.set_title("Hourly Demand Profile: Working Day vs. Non-Working Day (Mean & IQR)")
    ax.set_xlabel("Hour of Day")
    ax.set_ylabel("Hourly Rentals (cnt)")
    ax.set_xticks(range(0, 24, 2))
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    p1 = fig_dir / "01_hourly_profile_working_vs_nonworking.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    generated.append(str(p1))

    # 2. Monthly & Seasonal demand trend (2011 vs 2012 growth)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    monthly = df.groupby(["yr", "mnth"])["cnt"].mean().unstack(0)
    ax.plot(monthly.index, monthly[0], marker="s", linewidth=2, label="2011 (yr=0)")
    ax.plot(monthly.index, monthly[1], marker="o", linewidth=2, label="2012 (yr=1)")
    ax.set_title("Mean Hourly Demand by Month and Year (Trend + Seasonality)")
    ax.set_xlabel("Month")
    ax.set_ylabel("Mean Hourly Rentals")
    ax.set_xticks(range(1, 13))
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    p2 = fig_dir / "02_monthly_year_growth.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    generated.append(str(p2))

    # 3. Weekday & Holiday comparison
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    wd = df.groupby("weekday")["cnt"].mean()
    axes[0].bar([WEEKDAY_NAMES[i] for i in wd.index], wd.values, color="#2b6cb0")
    axes[0].set_title("Mean Hourly Demand by Weekday")
    axes[0].set_ylabel("Mean Hourly Rentals")
    axes[0].grid(axis="y", alpha=0.3)

    hol = df.groupby("holiday")["cnt"].mean()
    axes[1].bar(["Non-Holiday (0)", "Holiday (1)"], hol.values, color=["#4a5568", "#dd6b20"])
    axes[1].set_title("Mean Hourly Demand: Holiday vs. Non-Holiday")
    axes[1].grid(axis="y", alpha=0.3)
    fig.tight_layout()
    p3 = fig_dir / "03_weekday_and_holiday_demand.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    generated.append(str(p3))

    # 4. Autocorrelation at key hourly lags up to 14 days (336h)
    ts_series = df.set_index("timestamp")["cnt"].asfreq("1h")
    key_lags = np.array([1, 2, 3, 6, 12, 24, 48, 72, 96, 120, 144, 168, 336])
    ac_vals = [float(ts_series.autocorr(lag=int(lag))) for lag in key_lags]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.bar([str(lag) for lag in key_lags], ac_vals, color="#3182ce")
    ax.set_title("Hourly Demand Autocorrelation at Key Lags (24h Daily & 168h Weekly Peaks)")
    ax.set_xlabel("Lag (Hours)")
    ax.set_ylabel("Pearson Autocorrelation")
    ax.set_ylim(0, 1.0)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    p4 = fig_dir / "04_lag_autocorrelation.png"
    fig.savefig(p4, dpi=150)
    plt.close(fig)
    generated.append(str(p4))

    return generated


def main() -> None:
    df = load_hourly_data()
    summary = compute_eda_summary(df)
    figures = generate_eda_figures(df)
    summary["figures"] = figures

    DEFAULT_CONFIG.reports_dir.mkdir(parents=True, exist_ok=True)
    out_path = DEFAULT_CONFIG.reports_dir / "eda_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
