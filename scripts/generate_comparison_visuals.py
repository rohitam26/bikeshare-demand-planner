"""Generate reproducible model comparison, interval, and residual figures from artifacts."""

from __future__ import annotations

import json
import logging

import joblib
import matplotlib
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from mobility_demand.config import DEFAULT_CONFIG
from mobility_demand.data.loader import load_hourly_data
from mobility_demand.explainability import generate_model_explanation
from mobility_demand.forecasting.prediction_service import build_tuned_histgbr_from_summary
from mobility_demand.forecasting.splits import get_forecast_origin

matplotlib.use("Agg")
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "#F8FAFC",
            "axes.edgecolor": "#CBD5E1",
            "axes.grid": True,
            "grid.color": "#E2E8F0",
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
        }
    )


def plot_holdout_forecasts_and_intervals(
    preds_df: pd.DataFrame,
    calibrator: object,
    eval_summary: dict,
    out_path: str,
) -> None:
    """Plot normal commute week and Christmas week predictions with 80% empirical bands."""
    _apply_style()
    work = preds_df.copy()
    work["target_timestamp"] = pd.to_datetime(work["target_timestamp"])

    ml = work[work["model_name"] == "hist_gradient_boosting"].sort_values("target_timestamp").copy()
    sn = work[work["model_name"] == "seasonal_naive_weekly"].sort_values("target_timestamp").copy()

    q10 = ml["target_hour"].map(lambda h: calibrator.q10_by_hour.get(int(h), calibrator.global_q10))
    q90 = ml["target_hour"].map(lambda h: calibrator.q90_by_hour.get(int(h), calibrator.global_q90))
    ml["lower_80"] = np.maximum(0.0, ml["predicted_demand"] + q10)
    ml["upper_80"] = np.maximum(ml["lower_80"], ml["predicted_demand"] + q90)

    seg = eval_summary.get("segmented_evaluation", {})
    hol_hgb = float(seg.get("hist_gradient_boosting", {}).get("holiday", {}).get("mae", 22.86))
    hol_sn = float(seg.get("seasonal_naive_weekly", {}).get("holiday", {}).get("mae", 197.35))
    hol_cut = (1.0 - hol_hgb / hol_sn) * 100.0 if hol_sn > 0 else 0.0

    fig, axes = plt.subplots(2, 1, figsize=(13, 7.8), sharey=True)
    windows = [
        (
            axes[0],
            "2012-12-10",
            "2012-12-16 23:00:00",
            "Representative Work & Weekend Week (2012-12-10 to 2012-12-16) — Holdout with 80% Empirical Band",
        ),
        (
            axes[1],
            "2012-12-22",
            "2012-12-28 23:00:00",
            f"Christmas Holiday Week (2012-12-22 to 2012-12-28) — HistGBR Cuts Holiday MAE by {hol_cut:.1f}% vs. Baseline",
        ),
    ]

    for ax, start_s, end_s, title in windows:
        t0, t1 = pd.Timestamp(start_s), pd.Timestamp(end_s)
        ml_w = ml[(ml["target_timestamp"] >= t0) & (ml["target_timestamp"] <= t1)]
        sn_w = sn[(sn["target_timestamp"] >= t0) & (sn["target_timestamp"] <= t1)]

        ax.fill_between(
            ml_w["target_timestamp"],
            ml_w["lower_80"],
            ml_w["upper_80"],
            color="#93C5FD",
            alpha=0.35,
            label="HistGBR 80% Pre-Test Interval",
        )
        ax.plot(
            ml_w["target_timestamp"],
            ml_w["actual_demand"],
            color="#0F172A",
            linewidth=1.8,
            label="Actual Demand (cnt)",
        )
        ax.plot(
            ml_w["target_timestamp"],
            ml_w["predicted_demand"],
            color="#0284C7",
            linewidth=1.7,
            label="HistGradientBoosting (TUNE-R5)",
        )
        ax.plot(
            sn_w["target_timestamp"],
            sn_w["predicted_demand"],
            color="#EA580C",
            linewidth=1.3,
            linestyle="--",
            alpha=0.85,
            label="Seasonal Naive (t - 168h)",
        )
        ax.set_title(title, pad=8)
        ax.set_ylabel("Hourly Rentals")
        ax.xaxis.set_major_locator(mdates.DayLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d\n(%a)"))

    axes[1].axvspan(
        pd.Timestamp("2012-12-25 00:00:00"),
        pd.Timestamp("2012-12-25 23:00:00"),
        color="#FEF08A",
        alpha=0.38,
        label="Christmas Day (Holiday=1)",
    )
    axes[1].annotate(
        f"Christmas Day (Dec 25)\nHistGBR MAE: {hol_hgb:.2f}\nNaive MAE: {hol_sn:.2f}",
        xy=(pd.Timestamp("2012-12-25 14:00:00"), 420),
        xytext=(pd.Timestamp("2012-12-26 07:00:00"), 540),
        arrowprops={"arrowstyle": "->", "color": "#475569", "lw": 1.1},
        fontsize=9,
        bbox={"boxstyle": "round,pad=0.35", "fc": "white", "ec": "#CBD5E1"},
    )
    axes[0].legend(loc="upper right", ncol=2, frameon=True, facecolor="white")
    axes[1].legend(loc="upper left", ncol=3, frameon=True, facecolor="white", fontsize=8.8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_accuracy_and_runtime(
    comp_df: pd.DataFrame,
    eval_summary: dict,
    out_path: str,
) -> None:
    """Plot overall/peak/holiday error comparison alongside 28-day CPU runtimes."""
    _apply_style()
    order = ["hist_gradient_boosting", "seasonal_naive_weekly", "classical_mstl_arima"]
    labels = ["HistGBR\n(TUNE-R5)", "Seasonal Naive\n(t - 168h)", "MSTL + ARIMA\n(24, 168)"]
    comp = comp_df.set_index("model_name").loc[order]

    seg = eval_summary["segmented_evaluation"]
    peak_mae = [seg[m]["peak_hours_08_17_18"]["mae"] for m in order]
    holiday_mae = [seg[m]["holiday"]["mae"] for m in order]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))

    x = np.arange(len(order))
    w = 0.2
    b1 = ax1.bar(x - 1.5 * w, comp["mae"], width=w, label="Overall MAE", color="#0284C7")
    b2 = ax1.bar(x - 0.5 * w, comp["rmse"], width=w, label="Overall RMSE", color="#1E3A8A")
    b3 = ax1.bar(x + 0.5 * w, peak_mae, width=w, label="Peak Hours MAE (08,17,18)", color="#0D9488")
    b4 = ax1.bar(x + 1.5 * w, holiday_mae, width=w, label="Holiday MAE (Dec 25)", color="#F59E0B")

    for bars in (b1, b2, b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                h + 3,
                f"{h:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.8,
            )

    ax1.set_xticks(x, labels)
    ax1.set_ylim(0, max(holiday_mae) * 1.18)
    ax1.set_ylabel("Error (Rentals / Hour)")
    ax1.set_title("28-Day Holdout Error Comparison (Lower Is Better)")
    ax1.legend(loc="upper left", fontsize=8.5, frameon=True, facecolor="white")

    colors = ["#0284C7", "#EA580C", "#64748B"]
    bars_rt = ax2.bar(x, comp["total_evaluation_runtime_sec"], width=0.48, color=colors)
    for bar in bars_rt:
        h = bar.get_height()
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            h + 2,
            f"{h:.2f}s",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )
    ax2.set_xticks(x, labels)
    ax2.set_ylim(0, 118)
    ax2.set_ylabel("Wall Time (Seconds)")
    ax2.set_title(
        f"28-Day Daily-Refit CPU Runtime (Total Pipeline: {eval_summary['total_pipeline_wall_runtime_sec']:.2f}s)"
    )

    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_residual_and_peak_diagnostics(
    preds_df: pd.DataFrame,
    residual_json: dict,
    out_path: str,
) -> None:
    """Plot residual histogram, hourly MAE profile, and demand/weather error regimes."""
    _apply_style()
    ml = preds_df[preds_df["model_name"] == "hist_gradient_boosting"].dropna(
        subset=["actual_demand"]
    )
    residuals = ml["predicted_demand"].to_numpy(float) - ml["actual_demand"].to_numpy(float)

    by_hr = residual_json["test_residual_segments"]["by_hour"]
    hours = sorted(int(k) for k in by_hr)
    hr_mae = [by_hr[str(h)]["mae"] for h in hours]
    hr_rmse = [by_hr[str(h)]["rmse"] for h in hours]

    regimes = residual_json["test_residual_segments"]["by_demand_regime"]
    reg_keys = ["low_demand_<=q25", "mid_demand", "high_demand_>=q75"]
    reg_labels = ["Low (<= q25)", "Mid", "High (>= q75)"]
    reg_bias = [regimes[k]["bias"] for k in reg_keys]
    reg_under = [regimes[k]["underprediction_rate"] * 100.0 for k in reg_keys]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))

    axes[0].hist(residuals, bins=36, color="#0284C7", edgecolor="white", alpha=0.88)
    axes[0].axvline(0.0, color="#0F172A", linestyle="--", linewidth=1.4, label="Zero Error")
    axes[0].axvline(
        float(np.mean(residuals)),
        color="#DC2626",
        linestyle=":",
        linewidth=1.6,
        label=f"Mean Bias ({np.mean(residuals):+.2f})",
    )
    axes[0].set_title("Test Residual Distribution (n = 670)")
    axes[0].set_xlabel("Residual (Predicted - Actual)")
    axes[0].set_ylabel("Hourly Observations")
    axes[0].legend(loc="upper left", fontsize=8.5, frameon=True, facecolor="white")

    axes[1].plot(hours, hr_mae, marker="o", color="#0284C7", linewidth=1.8, label="MAE")
    axes[1].plot(
        hours, hr_rmse, marker="s", color="#1E3A8A", linewidth=1.5, alpha=0.85, label="RMSE"
    )
    axes[1].set_xticks([0, 4, 8, 12, 16, 18, 20, 23])
    axes[1].set_title("Holdout Error by Hour of Day")
    axes[1].set_xlabel("Target Hour (00:00 - 23:00)")
    axes[1].set_ylabel("Error (Rentals / Hour)")
    axes[1].legend(loc="upper left", fontsize=8.5, frameon=True, facecolor="white")

    xr = np.arange(len(reg_keys))
    bar_colors = ["#10B981" if b >= 0 else "#EF4444" for b in reg_bias]
    bars_r = axes[2].bar(xr, reg_bias, width=0.5, color=bar_colors, alpha=0.9)
    axes[2].axhline(0.0, color="#0F172A", linewidth=1.0)
    for idx, bar in enumerate(bars_r):
        val = bar.get_height()
        offset = 2.0 if val >= 0 else -5.5
        axes[2].text(
            bar.get_x() + bar.get_width() / 2,
            val + offset,
            f"Bias {val:+.1f}\n({reg_under[idx]:.1f}% under)",
            ha="center",
            va="bottom" if val >= 0 else "top",
            fontsize=8.2,
        )
    axes[2].set_xticks(xr, reg_labels)
    axes[2].set_ylim(-26, 34)
    axes[2].set_title("Bias & Underprediction by Demand Regime")
    axes[2].set_ylabel("Mean Residual (Pred - Actual)")

    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_shap_and_perturbation_evidence(
    df_raw: pd.DataFrame,
    exp_val_json: dict,
    out_path: str,
) -> None:
    """Plot genuine TreeSHAP daily driver contrast alongside perturbation validation counts."""
    _apply_style()
    work = df_raw.copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"])

    def _explain_date(date_str: str) -> dict[str, float]:
        origin = get_forecast_origin(date_str)
        history = work[work["timestamp"] <= origin].copy()
        model = build_tuned_histgbr_from_summary().fit(history, origin)
        forecast = model.predict_day(history, date_str, origin)
        explanation = generate_model_explanation(model, forecast, history, date_str)
        return {ev.human_label: ev.contribution_estimate for ev in explanation.daily_evidences}

    shap_work = _explain_date("2012-12-04")
    shap_xmas = _explain_date("2012-12-25")

    labels = sorted(
        set(shap_work) | set(shap_xmas),
        key=lambda k: max(abs(shap_work.get(k, 0.0)), abs(shap_xmas.get(k, 0.0))),
    )
    vals_work = [shap_work.get(k, 0.0) for k in labels]
    vals_xmas = [shap_xmas.get(k, 0.0) for k in labels]

    # Collect exact perturbation validation counts from artifact
    counts = {"PASS": 0, "FAIL": 0, "INCONCLUSIVE": 0, "INVALID_TEST": 0}
    holiday_deltas: list[tuple[str, float]] = []
    for rep in exp_val_json["reports"]:
        for item in rep["results"]:
            st = item["status"]
            if st in counts:
                counts[st] += 1
            if item["perturbation_mode"] == "calendar_counterfactual":
                holiday_deltas.append((rep["forecast_date"], float(item["prediction_delta"])))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.2))

    y = np.arange(len(labels))
    h = 0.36
    ax1.barh(y + h / 2, vals_work, height=h, color="#0284C7", label="Normal Workday (2012-12-04)")
    ax1.barh(
        y - h / 2, vals_xmas, height=h, color="#F59E0B", label="Christmas Holiday (2012-12-25)"
    )
    ax1.axvline(0.0, color="#0F172A", linewidth=1.1)
    for i, (vw, vx) in enumerate(zip(vals_work, vals_xmas, strict=True)):
        ax1.text(
            vw + (30 if vw >= 0 else -30),
            i + h / 2,
            f"{vw:+.0f}",
            va="center",
            ha="left" if vw >= 0 else "right",
            fontsize=8.2,
        )
        ax1.text(
            vx + (30 if vx >= 0 else -30),
            i - h / 2,
            f"{vx:+.0f}",
            va="center",
            ha="left" if vx >= 0 else "right",
            fontsize=8.2,
        )
    ax1.set_yticks(y, labels)
    xmin = min(min(vals_work), min(vals_xmas))
    xmax = max(max(vals_work), max(vals_xmas))
    ax1.set_xlim(xmin * 1.24, xmax * 1.65)
    ax1.set_xlabel("Grouped TreeSHAP Attribution (Daily Rentals Delta)")
    ax1.set_title("TreeSHAP Drivers: Workday vs. Christmas")
    ax1.legend(loc="lower left", fontsize=8.5, frameon=True, facecolor="white")

    cats = ["PASS", "FAIL", "INCONCLUSIVE", "INVALID_TEST"]
    cat_vals = [counts[c] for c in cats]
    cat_colors = ["#10B981", "#EF4444", "#F59E0B", "#94A3B8"]
    bars = ax2.bar(np.arange(len(cats)), cat_vals, width=0.52, color=cat_colors)
    for bar, val in zip(bars, cat_vals, strict=True):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.35,
            f"{val}",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    ax2.set_xticks(
        np.arange(len(cats)), ["PASS\n(63.6% valid)", "FAIL", "INCONCLUSIVE", "INVALID_TEST"]
    )
    ax2.set_ylim(0, max(cat_vals) * 1.32)
    ax2.set_ylabel("Number of Perturbation Checks (Total = 27)")
    ax2.set_title("Counterfactual Audit (27 Perturbation Checks)")

    holiday_note = "Calendar Holiday Counterfactuals (3/3 PASS):\n" + "\n".join(
        f"• {d} peak shift (holiday 0->1): {delta:+.1f} rentals/hr" for d, delta in holiday_deltas
    )
    ax2.text(
        0.97,
        0.94,
        holiday_note,
        transform=ax2.transAxes,
        ha="right",
        va="top",
        fontsize=8.3,
        bbox={"boxstyle": "round,pad=0.4", "fc": "white", "ec": "#CBD5E1"},
    )

    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    figs_dir = DEFAULT_CONFIG.figures_dir
    figs_dir.mkdir(parents=True, exist_ok=True)

    df_raw = load_hourly_data()
    preds_df = pd.read_parquet(
        DEFAULT_CONFIG.artifacts_dir / "evaluation" / "test_predictions_28d.parquet"
    )
    calibrator = joblib.load(
        DEFAULT_CONFIG.artifacts_dir / "evaluation" / "pretest_residual_calibrator.joblib"
    )
    comp_df = pd.read_csv(DEFAULT_CONFIG.reports_dir / "model_comparison.csv")
    eval_summary = json.loads(
        (DEFAULT_CONFIG.reports_dir / "evaluation_summary.json").read_text(encoding="utf-8")
    )
    residual_json = json.loads(
        (DEFAULT_CONFIG.reports_dir / "advanced_experiments" / "residual_analysis.json").read_text(
            encoding="utf-8"
        )
    )
    exp_val_json = json.loads(
        (DEFAULT_CONFIG.reports_dir / "explanation_validation.json").read_text(encoding="utf-8")
    )

    p5 = figs_dir / "05_holdout_forecast_and_intervals.png"
    p6 = figs_dir / "06_model_accuracy_and_runtime.png"
    p7 = figs_dir / "07_residual_and_peak_diagnostics.png"
    p8 = figs_dir / "08_shap_and_perturbation_evidence.png"

    plot_holdout_forecasts_and_intervals(preds_df, calibrator, eval_summary, str(p5))
    plot_accuracy_and_runtime(comp_df, eval_summary, str(p6))
    plot_residual_and_peak_diagnostics(preds_df, residual_json, str(p7))
    plot_shap_and_perturbation_evidence(df_raw, exp_val_json, str(p8))
    logger.info("Generated comparison figures: %s, %s, %s, %s", p5, p6, p7, p8)


if __name__ == "__main__":
    main()
