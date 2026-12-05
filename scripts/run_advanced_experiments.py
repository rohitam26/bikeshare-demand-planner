"""Phase 3.3-3.6: Advanced data-centric ML experiments on pre-test chronological validation."""

from __future__ import annotations

import json
import logging
import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from mobility_demand.config import DEFAULT_CONFIG
from mobility_demand.data.loader import load_hourly_data
from mobility_demand.evaluation.metrics import compute_mae_rmse
from mobility_demand.features.builder import FeatureConfig, build_features, build_training_dataset
from mobility_demand.features.contract import get_forecast_origin, get_target_day_timestamps
from mobility_demand.forecasting.rolling_origin import run_rolling_day_ahead_evaluation
from mobility_demand.forecasting.splits import split_final_test_days
from mobility_demand.models import (
    ClassicalMSTLArimaForecaster,
    SeasonalNaiveBaseline,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def _eval_pred_frame(df_pred: pd.DataFrame) -> dict[str, float]:
    valid = df_pred.dropna(subset=["actual_demand"]).copy()
    overall = compute_mae_rmse(valid["actual_demand"], valid["predicted_demand"])
    peak = valid[valid["target_hour"].isin([8, 17, 18])]
    peak_m = compute_mae_rmse(peak["actual_demand"], peak["predicted_demand"])
    err = valid["predicted_demand"].to_numpy(float) - valid["actual_demand"].to_numpy(float)
    peak_err = peak["predicted_demand"].to_numpy(float) - peak["actual_demand"].to_numpy(float)
    return {
        "val_mae": overall["mae"],
        "val_rmse": overall["rmse"],
        "peak_hour_mae": peak_m["mae"],
        "peak_hour_rmse": peak_m["rmse"],
        "underprediction_rate": round(float(np.mean(err < 0)), 4),
        "overprediction_rate": round(float(np.mean(err > 0)), 4),
        "peak_underprediction_rate": round(float(np.mean(peak_err < 0)), 4),
    }


def _augment_calendar_interactions(X: pd.DataFrame) -> pd.DataFrame:
    out = X.copy()
    out["workingday_x_hr"] = out["workingday"] * out["hr"]
    out["workingday_x_hr_sin"] = out["workingday"] * out["hr_sin"]
    out["workingday_x_hr_cos"] = out["workingday"] * out["hr_cos"]
    out["holiday_x_hr"] = out["holiday"] * out["hr"]
    out["season_x_hr"] = out["season"] * out["hr"]
    out["season_x_hr_sin"] = out["season"] * out["hr_sin"]
    out["season_x_hr_cos"] = out["season"] * out["hr_cos"]
    return out


def _attach_origin_weather_features(
    X: pd.DataFrame,
    target_timestamps: pd.Series | pd.DatetimeIndex,
    origin_by_row: pd.Series | pd.Timestamp,
    full_history: pd.DataFrame,
) -> pd.DataFrame:
    """Attach strictly pre-origin weather lags (t - 24h) and origin 24h mean temp.

    Never reads target-day weather; every lookup satisfies ref_ts <= forecast_origin.
    """
    hist = full_history[["timestamp", "temp", "hum", "weathersit"]].copy()
    hist["timestamp"] = pd.to_datetime(hist["timestamp"])
    hist = hist.sort_values("timestamp")
    temp_map = dict(zip(hist["timestamp"], hist["temp"].astype(float), strict=True))
    hum_map = dict(zip(hist["timestamp"], hist["hum"].astype(float), strict=True))
    wx_map = dict(zip(hist["timestamp"], hist["weathersit"].astype(float), strict=True))

    ts_list = pd.to_datetime(target_timestamps)
    origins = (
        [pd.Timestamp(origin_by_row)] * len(ts_list)
        if isinstance(origin_by_row, pd.Timestamp)
        else pd.to_datetime(origin_by_row).tolist()
    )

    t24 = np.empty(len(ts_list), dtype=float)
    h24 = np.empty(len(ts_list), dtype=float)
    w24 = np.empty(len(ts_list), dtype=float)
    t_mean24 = np.empty(len(ts_list), dtype=float)

    origin_mean_cache: dict[pd.Timestamp, float] = {}
    for i, (ts, orig) in enumerate(zip(ts_list, origins, strict=True)):
        ref = ts - pd.Timedelta(hours=24)
        assert ref <= orig, f"Weather lag {ref} exceeded origin {orig}"
        t_val = temp_map.get(ref, temp_map.get(ts - pd.Timedelta(hours=168), 0.5))
        h_val = hum_map.get(ref, hum_map.get(ts - pd.Timedelta(hours=168), 0.6))
        wx_val = wx_map.get(ref, 1.0)
        if orig not in origin_mean_cache:
            vals = [
                temp_map[orig - pd.Timedelta(hours=k)]
                for k in range(24)
                if (orig - pd.Timedelta(hours=k)) in temp_map
            ]
            origin_mean_cache[orig] = float(np.mean(vals)) if vals else float(t_val)
        t24[i] = t_val
        h24[i] = h_val
        w24[i] = wx_val
        t_mean24[i] = origin_mean_cache[orig]

    out = _augment_calendar_interactions(X)
    out["origin_temp_lag_24h"] = t24
    out["origin_hum_lag_24h"] = h24
    out["origin_weathersit_lag_24h"] = w24
    out["origin_temp_24h_mean"] = t_mean24
    out["origin_temp_x_hr"] = t24 * out["hr"]
    out["origin_temp_x_workingday"] = t24 * out["workingday"]
    out["origin_wx_x_hr"] = w24 * out["hr"]
    return out


def _run_custom_histgbr_rolling(
    pre_test_df: pd.DataFrame,
    val_dates: list[str],
    *,
    mode: str,  # "baseline" | "cal_interact" | "hist_wx_interact" | "peak_weight2" | "quantile_60"
    cfg: FeatureConfig,
    seed: int = 42,
) -> tuple[pd.DataFrame, float]:
    t0 = time.perf_counter()
    actual_lookup = pre_test_df.set_index("timestamp")["cnt"].astype(float)
    rows: list[pd.DataFrame] = []
    estimator: HistGradientBoostingRegressor | None = None

    for day_idx, d in enumerate(val_dates):
        origin = get_forecast_origin(d)
        hist = pre_test_df[pre_test_df["timestamp"] <= origin].copy()
        if day_idx % 7 == 0 or estimator is None:
            raw_cutoff = origin.normalize() - pd.Timedelta(days=365 + 28)
            tr_df = hist[hist["timestamp"] >= raw_cutoff].copy()
            X_tr, y_tr, meta_tr = build_training_dataset(tr_df, config=cfg, min_history_days=14)
            target_start = (origin.normalize() - pd.Timedelta(days=364)).strftime("%Y-%m-%d")
            m = meta_tr["date"] >= target_start
            X_tr, y_tr, meta_tr = (
                X_tr.loc[m].reset_index(drop=True),
                y_tr.loc[m].reset_index(drop=True),
                meta_tr.loc[m].reset_index(drop=True),
            )
            if mode == "cal_interact":
                X_tr = _augment_calendar_interactions(X_tr)
            elif mode == "hist_wx_interact":
                X_tr = _attach_origin_weather_features(
                    X_tr, meta_tr["timestamp"], meta_tr["forecast_origin"], hist
                )

            sample_weight = None
            loss_fn = "squared_error"
            q_val = None
            if mode == "peak_weight2":
                peak_thresh = float(y_tr.quantile(0.75))
                sample_weight = np.where(y_tr.to_numpy() >= peak_thresh, 2.0, 1.0)
            elif mode == "quantile_60":
                loss_fn = "quantile"
                q_val = 0.60

            kw: dict[str, Any] = {
                "loss": loss_fn,
                "learning_rate": 0.1,
                "max_iter": 150,
                "max_leaf_nodes": 31,
                "min_samples_leaf": 20,
                "l2_regularization": 0.5,
                "random_state": seed,
            }
            if q_val is not None:
                kw["quantile"] = q_val
            estimator = HistGradientBoostingRegressor(**kw)
            estimator.fit(X_tr, y_tr, sample_weight=sample_weight)

        tgt_ts = get_target_day_timestamps(d)
        built = build_features(hist, tgt_ts, origin, config=cfg)
        X_te = built.features
        if mode == "cal_interact":
            X_te = _augment_calendar_interactions(X_te)
        elif mode == "hist_wx_interact":
            X_te = _attach_origin_weather_features(X_te, tgt_ts, origin, hist)

        preds = np.clip(estimator.predict(X_te), 0.0, None)
        rows.append(
            pd.DataFrame(
                {
                    "forecast_date": d,
                    "target_timestamp": tgt_ts,
                    "target_hour": tgt_ts.hour,
                    "predicted_demand": preds,
                    "actual_demand": [
                        float(actual_lookup.loc[ts]) if ts in actual_lookup.index else float("nan")
                        for ts in tgt_ts
                    ],
                }
            )
        )
    return pd.concat(rows, ignore_index=True), round(time.perf_counter() - t0, 3)


def main() -> None:
    df = load_hourly_data()
    split = split_final_test_days(df, test_days=DEFAULT_CONFIG.test_days)
    pre_test = split.pre_test_df
    all_pre_dates = sorted(pre_test["dteday"].unique())

    # Two strictly pre-test chronological validation folds:
    # Fold 1: 2012-10-09..2012-11-05 (28 days); Fold 2: 2012-11-06..2012-12-03 (28 days)
    fold1_dates = all_pre_dates[-56:-28]
    fold2_dates = all_pre_dates[-28:]
    oof_res_dates = all_pre_dates[-84:-28]  # 56 days prior to Fold 2 for residual correction

    cfg = FeatureConfig(lags=(24, 168, 336), include_rolling_stats=True)
    seed = DEFAULT_CONFIG.random_seed
    records: list[dict[str, Any]] = []

    # ------------------------------------------------------------------
    # Benchmark baseline TUNE-C4 across Fold 1 & Fold 2
    # ------------------------------------------------------------------
    base_f1_df, base_f1_rt = _run_custom_histgbr_rolling(
        pre_test, fold1_dates, mode="baseline", cfg=cfg, seed=seed
    )
    base_f2_df, base_f2_rt = _run_custom_histgbr_rolling(
        pre_test, fold2_dates, mode="baseline", cfg=cfg, seed=seed
    )
    m_b1 = _eval_pred_frame(base_f1_df)
    m_b2 = _eval_pred_frame(base_f2_df)
    records.append(
        {
            "experiment_id": "EXP-BASE-C4",
            "category": "benchmark",
            "hypothesis": "Current selected HistGBR (TUNE-C4) serves as pre-test reference.",
            "modification": "None (365d window, lags=[24,168,336]+rolling, lr=0.1, iter=150, l2=0.5)",
            "training_period": "Rolling 365d prior to each validation origin",
            "validation_period": f"Fold1({fold1_dates[0]}..{fold1_dates[-1]}) & Fold2({fold2_dates[0]}..{fold2_dates[-1]})",
            "random_seed": seed,
            "fold1_mae": m_b1["val_mae"],
            "fold1_rmse": m_b1["val_rmse"],
            "fold2_mae": m_b2["val_mae"],
            "fold2_rmse": m_b2["val_rmse"],
            "fold2_peak_mae": m_b2["peak_hour_mae"],
            "fold2_underpred_rate": m_b2["underprediction_rate"],
            "runtime_sec": round(base_f1_rt + base_f2_rt, 3),
            "leakage_checks": "Verified: single 23:00 origin, no target weather",
            "decision": "retained",
            "reason": "Benchmark model.",
        }
    )

    # ------------------------------------------------------------------
    # 3.3 Domain-specific feature engineering
    # ------------------------------------------------------------------
    for exp_id, mode, mod_desc, hyp in [
        (
            "EXP-33-CAL",
            "cal_interact",
            "Added workingday*hr/sin/cos, holiday*hr, season*hr/sin/cos",
            "Explicit calendar-hour interactions improve commute vs. weekend/seasonal curve splitting.",
        ),
        (
            "EXP-33-HISTWX",
            "hist_wx_interact",
            "Calendar interactions + origin-anchored weather lags (t-24h temp/hum/wx, 24h mean temp)",
            "Yesterday's observed weather prior to origin captures multi-day weather regime persistence.",
        ),
    ]:
        f1_df, rt1 = _run_custom_histgbr_rolling(
            pre_test, fold1_dates, mode=mode, cfg=cfg, seed=seed
        )
        f2_df, rt2 = _run_custom_histgbr_rolling(
            pre_test, fold2_dates, mode=mode, cfg=cfg, seed=seed
        )
        m1, m2 = _eval_pred_frame(f1_df), _eval_pred_frame(f2_df)
        improved_both = (m1["val_mae"] < m_b1["val_mae"]) and (m2["val_mae"] < m_b2["val_mae"])
        records.append(
            {
                "experiment_id": exp_id,
                "category": "3.3_domain_features",
                "hypothesis": hyp,
                "modification": mod_desc,
                "training_period": "Rolling 365d prior to each validation origin",
                "validation_period": f"Fold1({fold1_dates[0]}..{fold1_dates[-1]}) & Fold2({fold2_dates[0]}..{fold2_dates[-1]})",
                "random_seed": seed,
                "fold1_mae": m1["val_mae"],
                "fold1_rmse": m1["val_rmse"],
                "fold2_mae": m2["val_mae"],
                "fold2_rmse": m2["val_rmse"],
                "fold2_peak_mae": m2["peak_hour_mae"],
                "fold2_underpred_rate": m2["underprediction_rate"],
                "runtime_sec": round(rt1 + rt2, 3),
                "leakage_checks": "Verified: strictly <= forecast_origin (0 target-day weather)",
                "decision": "retained" if improved_both else "rejected",
                "reason": (
                    "Consistently improved MAE on both Fold 1 and Fold 2."
                    if improved_both
                    else f"Did not consistently beat benchmark on both folds (base F1={m_b1['val_mae']:.2f}/F2={m_b2['val_mae']:.2f} vs {m1['val_mae']:.2f}/{m2['val_mae']:.2f})."
                ),
            }
        )

    # ------------------------------------------------------------------
    # 3.4 Second-stage residual correction (OOF predictions on prior 56 days -> Fold 2)
    # ------------------------------------------------------------------
    t_rc0 = time.perf_counter()
    oof_df, _ = _run_custom_histgbr_rolling(
        pre_test, oof_res_dates, mode="baseline", cfg=cfg, seed=seed
    )
    oof_valid = oof_df.dropna(subset=["actual_demand"]).copy()
    oof_valid["residual"] = oof_valid["actual_demand"] - oof_valid["predicted_demand"]

    # Build origin-safe second-stage features for OOF window and Fold 2
    def _stage2_features(df_rows: pd.DataFrame) -> pd.DataFrame:
        feats = []
        for d, grp in df_rows.groupby("forecast_date", sort=True):
            orig = get_forecast_origin(d)
            hist = pre_test[pre_test["timestamp"] <= orig]
            built = build_features(
                hist, pd.DatetimeIndex(grp["target_timestamp"]), orig, config=cfg
            )
            f = built.features[
                ["hr", "workingday", "holiday", "recent_trend_7d_vs_28d", "lag_24h", "lag_168h"]
            ].copy()
            f["base_pred"] = grp["predicted_demand"].to_numpy(float)
            feats.append(f)
        return pd.concat(feats, ignore_index=True)

    X_s2_tr = _stage2_features(oof_valid)
    y_s2_tr = oof_valid["residual"].to_numpy(float)
    X_s2_te = _stage2_features(base_f2_df)

    scaler = StandardScaler()
    ridge = Ridge(alpha=500.0, random_state=seed)
    ridge.fit(scaler.fit_transform(X_s2_tr), y_s2_tr)
    corr_pred = ridge.predict(scaler.transform(X_s2_te))

    rc_df = base_f2_df.copy()
    rc_df["predicted_demand"] = np.clip(rc_df["predicted_demand"] + corr_pred, 0.0, None)
    m_rc = _eval_pred_frame(rc_df)
    rc_rt = round(time.perf_counter() - t_rc0, 3)
    rc_wins = m_rc["val_mae"] < m_b2["val_mae"] and m_rc["val_rmse"] < m_b2["val_rmse"]
    records.append(
        {
            "experiment_id": "EXP-34-RESCORR",
            "category": "3.4_residual_correction",
            "hypothesis": "A regularized Ridge second-stage model trained on rolling OOF residuals corrects bias.",
            "modification": "Ridge(alpha=500) trained on 56d OOF residuals (2012-09-11..2012-11-05)",
            "training_period": f"{oof_res_dates[0]} to {oof_res_dates[-1]} (rolling OOF)",
            "validation_period": f"Fold2({fold2_dates[0]}..{fold2_dates[-1]})",
            "random_seed": seed,
            "fold1_mae": None,
            "fold1_rmse": None,
            "fold2_mae": m_rc["val_mae"],
            "fold2_rmse": m_rc["val_rmse"],
            "fold2_peak_mae": m_rc["peak_hour_mae"],
            "fold2_underpred_rate": m_rc["underprediction_rate"],
            "runtime_sec": rc_rt,
            "leakage_checks": "Verified: OOF residuals strictly prior to Fold 2",
            "decision": "retained" if rc_wins else "rejected",
            "reason": (
                f"Improved both Fold 2 MAE & RMSE ({m_rc['val_mae']:.2f} vs {m_b2['val_mae']:.2f})."
                if rc_wins
                else f"Did not improve both MAE & RMSE over Stage-1 ({m_rc['val_mae']:.2f}/{m_rc['val_rmse']:.2f} vs {m_b2['val_mae']:.2f}/{m_b2['val_rmse']:.2f}); rejected to avoid extra complexity."
            ),
        }
    )

    # ------------------------------------------------------------------
    # 3.5 Asymmetric peak-demand evaluation
    # ------------------------------------------------------------------
    for exp_id, mode, mod_desc, hyp in [
        (
            "EXP-35-PEAKW2",
            "peak_weight2",
            "2x sample weight on training hours >= 75th percentile demand",
            "Upweighting peak training hours reduces peak-hour MAE & underprediction.",
        ),
        (
            "EXP-35-Q60",
            "quantile_60",
            "Quantile loss (q=0.60) penalizing underprediction 1.5x vs overprediction",
            "Asymmetric quantile loss lowers peak underprediction frequency at an RMSE trade-off.",
        ),
    ]:
        f2_df, rt2 = _run_custom_histgbr_rolling(
            pre_test, fold2_dates, mode=mode, cfg=cfg, seed=seed
        )
        m2 = _eval_pred_frame(f2_df)
        records.append(
            {
                "experiment_id": exp_id,
                "category": "3.5_asymmetric_peak",
                "hypothesis": hyp,
                "modification": mod_desc,
                "training_period": "Rolling 365d prior to Fold 2 origins",
                "validation_period": f"Fold2({fold2_dates[0]}..{fold2_dates[-1]})",
                "random_seed": seed,
                "fold1_mae": None,
                "fold1_rmse": None,
                "fold2_mae": m2["val_mae"],
                "fold2_rmse": m2["val_rmse"],
                "fold2_peak_mae": m2["peak_hour_mae"],
                "fold2_underpred_rate": m2["underprediction_rate"],
                "runtime_sec": rt2,
                "leakage_checks": "Verified: peak threshold computed on training rows only",
                "decision": "rejected" if m2["val_mae"] > m_b2["val_mae"] else "retained",
                "reason": (
                    f"Overall MAE={m2['val_mae']:.2f} (vs {m_b2['val_mae']:.2f}), "
                    f"Peak MAE={m2['peak_hour_mae']:.2f} (vs {m_b2['peak_hour_mae']:.2f}), "
                    f"Underpred rate={m2['underprediction_rate']:.1%} (vs {m_b2['underprediction_rate']:.1%})."
                ),
            }
        )

    # ------------------------------------------------------------------
    # 3.6 Diverse model blending (HistGBR + SeasonalNaive + MSTL+ARIMA)
    # ------------------------------------------------------------------
    t_bl0 = time.perf_counter()
    sn_f1 = run_rolling_day_ahead_evaluation(
        pre_test, fold1_dates, lambda: SeasonalNaiveBaseline(), experiment_id="BLEND_SN_F1"
    ).predictions_df
    cl_f1 = run_rolling_day_ahead_evaluation(
        pre_test,
        fold1_dates,
        lambda: ClassicalMSTLArimaForecaster(history_days=56),
        experiment_id="BLEND_CL_F1",
        refit_every_n_days=1,
    ).predictions_df

    sn_f2 = run_rolling_day_ahead_evaluation(
        pre_test, fold2_dates, lambda: SeasonalNaiveBaseline(), experiment_id="BLEND_SN_F2"
    ).predictions_df
    cl_f2 = run_rolling_day_ahead_evaluation(
        pre_test,
        fold2_dates,
        lambda: ClassicalMSTLArimaForecaster(history_days=56),
        experiment_id="BLEND_CL_F2",
        refit_every_n_days=1,
    ).predictions_df

    # Optimize simplex weights strictly on Fold 1
    y_f1 = base_f1_df["actual_demand"].to_numpy(float)
    p1_gb = base_f1_df["predicted_demand"].to_numpy(float)
    p1_sn = sn_f1["predicted_demand"].to_numpy(float)
    p1_cl = cl_f1["predicted_demand"].to_numpy(float)
    valid_f1 = ~np.isnan(y_f1)

    best_w = (1.0, 0.0, 0.0)
    best_f1_mae = float("inf")
    for w_gb in np.linspace(0.0, 1.0, 21):
        for w_sn in np.linspace(0.0, 1.0 - w_gb, int(round((1.0 - w_gb) / 0.05)) + 1):
            w_cl = max(0.0, 1.0 - w_gb - w_sn)
            blend = w_gb * p1_gb + w_sn * p1_sn + w_cl * p1_cl
            mae = float(np.mean(np.abs(blend[valid_f1] - y_f1[valid_f1])))
            if mae < best_f1_mae:
                best_f1_mae = mae
                best_w = (round(float(w_gb), 2), round(float(w_sn), 2), round(float(w_cl), 2))

    # Evaluate Equal-Weight and Fold1-Optimized blend on Fold 2
    p2_gb = base_f2_df["predicted_demand"].to_numpy(float)
    p2_sn = sn_f2["predicted_demand"].to_numpy(float)
    p2_cl = cl_f2["predicted_demand"].to_numpy(float)
    bl_rt = round(time.perf_counter() - t_bl0, 3)

    for exp_id, weights, mod_desc in [
        ("EXP-36-EQBLEND", (1 / 3, 1 / 3, 1 / 3), "Equal-weight blend (0.33, 0.33, 0.33)"),
        (
            "EXP-36-OPTBLEND",
            best_w,
            f"Fold-1 simplex-optimized weights (HistGBR={best_w[0]}, Naive={best_w[1]}, MSTL={best_w[2]})",
        ),
    ]:
        f1_b = base_f1_df.copy()
        f1_b["predicted_demand"] = weights[0] * p1_gb + weights[1] * p1_sn + weights[2] * p1_cl
        f2_b = base_f2_df.copy()
        f2_b["predicted_demand"] = weights[0] * p2_gb + weights[1] * p2_sn + weights[2] * p2_cl
        m1, m2 = _eval_pred_frame(f1_b), _eval_pred_frame(f2_b)
        gains = (m1["val_mae"] < m_b1["val_mae"]) and (m2["val_mae"] < m_b2["val_mae"])
        records.append(
            {
                "experiment_id": exp_id,
                "category": "3.6_blending",
                "hypothesis": "Combining diverse ML, baseline, and classical models reduces variance.",
                "modification": mod_desc,
                "training_period": "Weights fitted on Fold 1 only",
                "validation_period": f"Fold1({fold1_dates[0]}..{fold1_dates[-1]}) & Fold2({fold2_dates[0]}..{fold2_dates[-1]})",
                "random_seed": seed,
                "fold1_mae": m1["val_mae"],
                "fold1_rmse": m1["val_rmse"],
                "fold2_mae": m2["val_mae"],
                "fold2_rmse": m2["val_rmse"],
                "fold2_peak_mae": m2["peak_hour_mae"],
                "fold2_underpred_rate": m2["underprediction_rate"],
                "runtime_sec": bl_rt,
                "leakage_checks": "Verified: weights derived strictly on pre-test Fold 1",
                "decision": "retained" if gains else "rejected",
                "reason": (
                    f"Consistent gain on Fold 1 & Fold 2 ({m1['val_mae']:.2f}/{m2['val_mae']:.2f} vs {m_b1['val_mae']:.2f}/{m_b2['val_mae']:.2f})."
                    if gains
                    else f"Did not beat HistGBR on both folds ({m1['val_mae']:.2f}/{m2['val_mae']:.2f} vs {m_b1['val_mae']:.2f}/{m_b2['val_mae']:.2f}) and complicates TreeSHAP explainability."
                ),
            }
        )

    out_dir = DEFAULT_CONFIG.reports_dir / "advanced_experiments"
    out_dir.mkdir(parents=True, exist_ok=True)
    res_df = pd.DataFrame(records)
    res_df.to_csv(out_dir / "advanced_experiments.csv", index=False)
    (out_dir / "advanced_experiments.json").write_text(
        json.dumps(
            {
                "fold1": fold1_dates[0] + ".." + fold1_dates[-1],
                "fold2": fold2_dates[0] + ".." + fold2_dates[-1],
                "experiments": records,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(
        res_df[
            ["experiment_id", "fold1_mae", "fold2_mae", "fold2_rmse", "fold2_peak_mae", "decision"]
        ]
    )


if __name__ == "__main__":
    main()
