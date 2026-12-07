"""Counterfactual perturbation validation for model explanations.

Separates SHAP local attribution from counterfactual sensitivity testing and
rebuilds dependent lag/rolling features consistently via ``build_features``
when perturbing historical demand observations.
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
import pandas as pd
import shap
from pydantic import BaseModel, Field

from mobility_demand.explainability.feature_attribution import FACTOR_GROUP_MAP
from mobility_demand.features.builder import build_features
from mobility_demand.features.contract import (
    FORBIDDEN_TARGET_OBSERVED_COLUMNS,
    LeakageError,
    get_forecast_origin,
)
from mobility_demand.models.gradient_boosting import HistGBRForecaster

ValidationStatus = Literal["PASS", "FAIL", "INCONCLUSIVE", "INVALID_TEST"]
PerturbationMode = Literal[
    "history_consistent",
    "calendar_counterfactual",
    "isolated_raw_probe",
]


class PerturbationCheckResult(BaseModel):
    """Detailed audit record for one explanation validation perturbation check."""

    check_name: str
    factor_key: str
    human_label: str
    selected_model: str
    forecast_date: str
    target_timestamp: str
    perturbation_mode: PerturbationMode
    original_value: float
    perturbed_value: float
    original_prediction: float
    new_prediction: float
    prediction_delta: float
    original_shap_contribution: float
    expected_direction: Literal["increase", "decrease", "indeterminate"]
    observed_direction: Literal["increase", "decrease", "no_change"]
    is_realistic: bool
    interaction_inconclusive: bool
    status: ValidationStatus
    passed: bool
    is_synthetic_combination: bool = False
    interpretation: str


class ExplanationValidationReport(BaseModel):
    """Summary of explanation perturbation validation checks with 4-way outcomes."""

    forecast_date: str
    model_name: str
    total_checks: int
    passed_checks: int
    failed_checks: int
    inconclusive_checks: int
    invalid_test_checks: int
    valid_conclusive_pass_rate: float
    overall_pass_rate: float
    results: list[PerturbationCheckResult] = Field(default_factory=list)


def _compute_group_shap_at_row(
    model: HistGBRForecaster,
    row_df: pd.DataFrame,
) -> dict[str, float]:
    """Return exact TreeSHAP contributions summed by domain concept group."""
    if model.estimator is None:
        return {}
    explainer = shap.TreeExplainer(model.estimator)
    sv = np.asarray(explainer.shap_values(row_df), dtype=float)[0]
    grouped: dict[str, float] = {}
    for fname, val in zip(row_df.columns, sv, strict=True):
        g_key = FACTOR_GROUP_MAP.get(fname, ("other", "", ""))[0]
        grouped[g_key] = grouped.get(g_key, 0.0) + float(val)
        grouped[fname] = float(val)
    return grouped


def _classify_outcome(
    *,
    delta: float,
    expected_direction: Literal["increase", "decrease", "indeterminate"],
    is_isolated_inconsistent: bool = False,
    tolerance: float = 0.5,
) -> tuple[
    Literal["increase", "decrease", "no_change"],
    ValidationStatus,
    bool,
]:
    if delta > tolerance:
        obs_dir: Literal["increase", "decrease", "no_change"] = "increase"
    elif delta < -tolerance:
        obs_dir = "decrease"
    else:
        obs_dir = "no_change"

    if is_isolated_inconsistent or expected_direction == "indeterminate":
        return obs_dir, "INVALID_TEST", False
    if obs_dir == "no_change":
        # Tree ensembles have piecewise-constant splits; zero delta inside a leaf bucket
        # is inconclusive rather than falsifying the attribution.
        return obs_dir, "INCONCLUSIVE", True
    if obs_dir == expected_direction:
        return obs_dir, "PASS", False
    return obs_dir, "FAIL", False


def validate_histgbr_perturbations(
    model: HistGBRForecaster,
    features_df: pd.DataFrame,
    timestamps: pd.DatetimeIndex,
    *,
    history: pd.DataFrame | None = None,
    peak_row_idx: int | None = None,
) -> ExplanationValidationReport:
    """Validate model sensitivity at the highest predicted peak hour.

    When ``history`` is provided, historical demand perturbations modify pre-origin
    counts in ``history`` and rebuild *all* dependent lags and rolling statistics via
    ``build_features`` to prevent inconsistent derived-feature artifacts.
    """
    if model.estimator is None:
        raise RuntimeError("HistGBRForecaster must be fitted before perturbation validation.")

    base_preds = np.clip(model.estimator.predict(features_df), 0.0, None)
    idx = int(np.argmax(base_preds)) if peak_row_idx is None else peak_row_idx
    ts = pd.Timestamp(timestamps[idx])
    date_str = timestamps[0].strftime("%Y-%m-%d")
    ts_str = ts.strftime("%Y-%m-%d %H:%M")
    base_row = features_df.iloc[[idx]].copy()
    orig_pred = float(base_preds[idx])
    shap_map = _compute_group_shap_at_row(model, base_row)
    origin = get_forecast_origin(date_str)

    results: list[PerturbationCheckResult] = []

    def _record_row_check(
        *,
        check_name: str,
        factor_key: str,
        human_label: str,
        shap_key: str,
        perturbation_mode: PerturbationMode,
        orig_val: float,
        pert_val: float,
        mod_row: pd.DataFrame,
        expected_direction: Literal["increase", "decrease", "indeterminate"],
        is_realistic: bool,
        is_isolated_inconsistent: bool = False,
        is_synthetic: bool = False,
        note: str = "",
    ) -> None:
        if factor_key in FORBIDDEN_TARGET_OBSERVED_COLUMNS:
            raise LeakageError(f"Cannot perturb forbidden column {factor_key}.")
        new_pred = float(np.clip(model.estimator.predict(mod_row)[0], 0.0, None))
        delta = new_pred - orig_pred
        obs_dir, status, inconclusive = _classify_outcome(
            delta=delta,
            expected_direction=expected_direction,
            is_isolated_inconsistent=is_isolated_inconsistent,
        )
        orig_shap = round(float(shap_map.get(shap_key, 0.0)), 2)
        results.append(
            PerturbationCheckResult(
                check_name=check_name,
                factor_key=factor_key,
                human_label=human_label,
                selected_model=model.name,
                forecast_date=date_str,
                target_timestamp=ts_str,
                perturbation_mode=perturbation_mode,
                original_value=round(orig_val, 2),
                perturbed_value=round(pert_val, 2),
                original_prediction=round(orig_pred, 1),
                new_prediction=round(new_pred, 1),
                prediction_delta=round(delta, 1),
                original_shap_contribution=orig_shap,
                expected_direction=expected_direction,
                observed_direction=obs_dir,
                is_realistic=is_realistic,
                interaction_inconclusive=inconclusive,
                status=status,
                passed=(status == "PASS"),
                is_synthetic_combination=is_synthetic,
                interpretation=(
                    f"[{status}] {note}Changed '{human_label}' from {orig_val:.1f} to "
                    f"{pert_val:.1f}; prediction shifted by {delta:+.1f} "
                    f"({orig_pred:.1f} -> {new_pred:.1f}; TreeSHAP={orig_shap:+.1f})."
                ),
            )
        )

    # ------------------------------------------------------------------
    # 1. History-consistent counterfactuals (rebuilding dependent features)
    # ------------------------------------------------------------------
    if history is not None:
        hist_clean = history.copy()
        hist_clean["timestamp"] = pd.to_datetime(hist_clean["timestamp"])
        hist_clean["cnt"] = hist_clean["cnt"].astype(float)
        hist_clean = hist_clean[hist_clean["timestamp"] <= origin].copy()

        def _rebuild_row_from_history(mut_hist: pd.DataFrame) -> pd.DataFrame:
            rebuilt = build_features(
                history=mut_hist,
                target_timestamps=pd.DatetimeIndex([ts]),
                forecast_origin=origin,
                config=model.feature_config,
            )
            return rebuilt.features

        # 1a & 1b: Previous-week same-hour (t - 168h) uplift & drop
        t_168 = ts - pd.Timedelta(hours=168)
        mask_168 = hist_clean["timestamp"] == t_168
        if mask_168.any() and "lag_168h" in base_row.columns:
            orig_168 = float(hist_clean.loc[mask_168, "cnt"].iloc[0])

            h_up = hist_clean.copy()
            new_168_up = max(orig_168 * 1.35, orig_168 + 80.0)
            h_up.loc[mask_168, "cnt"] = new_168_up
            _record_row_check(
                check_name="Weekly same-hour uplift (history-consistent)",
                factor_key="lag_168h",
                human_label="Demand at this hour during previous weeks",
                shap_key="weekly_pattern",
                perturbation_mode="history_consistent",
                orig_val=orig_168,
                pert_val=new_168_up,
                mod_row=_rebuild_row_from_history(h_up),
                expected_direction="increase",
                is_realistic=True,
                note="Rebuilt dependent rolling stats consistently. ",
            )

            h_dn = hist_clean.copy()
            new_168_dn = max(5.0, orig_168 * 0.55)
            h_dn.loc[mask_168, "cnt"] = new_168_dn
            _record_row_check(
                check_name="Weekly same-hour drop (history-consistent)",
                factor_key="lag_168h",
                human_label="Demand at this hour during previous weeks",
                shap_key="weekly_pattern",
                perturbation_mode="history_consistent",
                orig_val=orig_168,
                pert_val=new_168_dn,
                mod_row=_rebuild_row_from_history(h_dn),
                expected_direction="decrease",
                is_realistic=True,
                note="Rebuilt dependent rolling stats consistently. ",
            )

        # 1c: Multi-week same-hour regime uplift (t-168h and t-336h scaled together)
        t_336 = ts - pd.Timedelta(hours=336)
        mask_2w = hist_clean["timestamp"].isin([t_168, t_336])
        if mask_2w.sum() >= 1 and "same_hour_rolling_mean_4w" in base_row.columns:
            orig_sh_mean = float(base_row["same_hour_rolling_mean_4w"].iloc[0])
            h_2w = hist_clean.copy()
            h_2w.loc[mask_2w, "cnt"] = np.maximum(h_2w.loc[mask_2w, "cnt"] * 1.40, 80.0)
            mod_2w = _rebuild_row_from_history(h_2w)
            _record_row_check(
                check_name="Multi-week same-hour regime uplift (history-consistent)",
                factor_key="same_hour_rolling_mean_4w",
                human_label="Four-week same-hour historical average",
                shap_key="weekly_pattern",
                perturbation_mode="history_consistent",
                orig_val=orig_sh_mean,
                pert_val=float(mod_2w["same_hour_rolling_mean_4w"].iloc[0]),
                mod_row=mod_2w,
                expected_direction="increase",
                is_realistic=True,
                note="Scaled t-168h & t-336h in history and rebuilt all features. ",
            )

        # 1d: Trailing 7-day demand level uplift (+25% across all hours in last 7 days)
        mask_7d = hist_clean["timestamp"] >= (origin - pd.Timedelta(hours=167))
        if mask_7d.any() and "recent_7d_mean" in base_row.columns:
            orig_7d = float(base_row["recent_7d_mean"].iloc[0])
            h_7d = hist_clean.copy()
            h_7d.loc[mask_7d, "cnt"] = h_7d.loc[mask_7d, "cnt"] * 1.25
            mod_7d = _rebuild_row_from_history(h_7d)
            _record_row_check(
                check_name="Trailing 7-day regime uplift (history-consistent)",
                factor_key="recent_7d_mean",
                human_label="Demand observed during recent days",
                shap_key="recent_demand",
                perturbation_mode="history_consistent",
                orig_val=orig_7d,
                pert_val=float(mod_7d["recent_7d_mean"].iloc[0]),
                mod_row=mod_7d,
                expected_direction="increase",
                is_realistic=True,
                note="Scaled trailing 7d history and rebuilt lags/trends consistently. ",
            )

        # 1e: Yesterday same-hour drop (t - 24h * 0.5 in history)
        t_24 = ts - pd.Timedelta(hours=24)
        mask_24 = hist_clean["timestamp"] == t_24
        if mask_24.any() and "lag_24h" in base_row.columns:
            orig_24 = float(hist_clean.loc[mask_24, "cnt"].iloc[0])
            h_24 = hist_clean.copy()
            new_24 = max(2.0, orig_24 * 0.5)
            h_24.loc[mask_24, "cnt"] = new_24
            _record_row_check(
                check_name="Yesterday same-hour drop (history-consistent)",
                factor_key="lag_24h",
                human_label="Demand at this hour yesterday",
                shap_key="recent_demand",
                perturbation_mode="history_consistent",
                orig_val=orig_24,
                pert_val=new_24,
                mod_row=_rebuild_row_from_history(h_24),
                expected_direction="decrease",
                is_realistic=True,
                note="Rebuilt dependent recent-day stats consistently. ",
            )
    else:
        # Fallback when caller provides only features_df without raw history
        if "lag_168h" in base_row.columns:
            orig_168 = float(base_row["lag_168h"].iloc[0])
            mod_row = base_row.copy()
            new_168 = max(orig_168 * 1.35, orig_168 + 80.0)
            mod_row["lag_168h"] = new_168
            _record_row_check(
                check_name="Weekly anchor uplift (isolated raw probe)",
                factor_key="lag_168h",
                human_label="Demand at this hour during previous weeks",
                shap_key="weekly_pattern",
                perturbation_mode="isolated_raw_probe",
                orig_val=orig_168,
                pert_val=new_168,
                mod_row=mod_row,
                expected_direction="increase",
                is_realistic=False,
                note="Direct row probe without raw history rebuild. ",
            )

    # ------------------------------------------------------------------
    # 2. Calendar schedule counterfactual (working commute peak -> holiday)
    # ------------------------------------------------------------------
    if "holiday" in base_row.columns and "workingday" in base_row.columns:
        cur_hol = int(round(float(base_row["holiday"].iloc[0])))
        cur_wd = int(round(float(base_row["workingday"].iloc[0])))
        if cur_hol == 0 and cur_wd == 1 and ts.hour in (7, 8, 9, 17, 18, 19):
            mod_cal = base_row.copy()
            mod_cal["holiday"] = 1.0
            mod_cal["workingday"] = 0.0
            _record_row_check(
                check_name="Commute peak holiday schedule shift",
                factor_key="holiday",
                human_label="Public holiday schedule flag",
                shap_key="day_type_calendar",
                perturbation_mode="calendar_counterfactual",
                orig_val=0.0,
                pert_val=1.0,
                mod_row=mod_cal,
                expected_direction="decrease",
                is_realistic=True,
                is_synthetic=True,
                note="[Synthetic schedule counterfactual] ",
            )

    # ------------------------------------------------------------------
    # 3. Diagnostic isolated probe (proves why inconsistent edits are invalid)
    # ------------------------------------------------------------------
    if "recent_7d_mean" in base_row.columns and "recent_trend_7d_vs_28d" in base_row.columns:
        orig_7d = float(base_row["recent_7d_mean"].iloc[0])
        new_7d = max(orig_7d * 1.30, orig_7d + 50.0)
        mod_iso = base_row.copy()
        mod_iso["recent_7d_mean"] = new_7d
        # Deliberately omit updating recent_trend_7d_vs_28d to flag inconsistency
        _record_row_check(
            check_name="Isolated 7d mean without trend update (consistency audit)",
            factor_key="recent_7d_mean",
            human_label="Recent 7-day average (isolated raw column)",
            shap_key="recent_demand",
            perturbation_mode="isolated_raw_probe",
            orig_val=orig_7d,
            pert_val=new_7d,
            mod_row=mod_iso,
            expected_direction="indeterminate",
            is_realistic=False,
            is_isolated_inconsistent=True,
            is_synthetic=True,
            note="Leaves derived 7d-vs-28d trend inconsistent; flagged INVALID_TEST. ",
        )

    total = len(results)
    passed_cnt = sum(1 for r in results if r.status == "PASS")
    failed_cnt = sum(1 for r in results if r.status == "FAIL")
    inc_cnt = sum(1 for r in results if r.status == "INCONCLUSIVE")
    inv_cnt = sum(1 for r in results if r.status == "INVALID_TEST")
    conclusive_valid = passed_cnt + failed_cnt

    return ExplanationValidationReport(
        forecast_date=date_str,
        model_name=model.name,
        total_checks=total,
        passed_checks=passed_cnt,
        failed_checks=failed_cnt,
        inconclusive_checks=inc_cnt,
        invalid_test_checks=inv_cnt,
        valid_conclusive_pass_rate=round(passed_cnt / conclusive_valid, 4)
        if conclusive_valid > 0
        else 0.0,
        overall_pass_rate=round(passed_cnt / total, 4) if total > 0 else 0.0,
        results=results,
    )


def evaluate_28d_concept_group_trust(
    df: pd.DataFrame,
    test_dates: list[str],
    model_factory: Any,
) -> dict[str, Any]:
    """Compute 28-day faithfulness, reconciliation, and jargon-safety metrics."""
    from mobility_demand.explainability.natural_language import (
        assert_no_technical_jargon,
        generate_model_explanation,
    )

    work = df.copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"])
    work["cnt"] = work["cnt"].astype(float)

    max_additivity_err = 0.0
    jargon_leaks = 0
    total_explanations_checked = 0
    probe_records: list[dict[str, Any]] = []

    for d in sorted(test_dates):
        origin = get_forecast_origin(d)
        hist = work[work["timestamp"] <= origin].copy()
        model: HistGBRForecaster = model_factory()
        model.fit(hist, origin)
        fc = model.predict_day(hist, d, origin)
        features_df: pd.DataFrame = fc.metadata["features"]
        assert model.estimator is not None

        explainer = shap.TreeExplainer(model.estimator)
        sv = np.asarray(explainer.shap_values(features_df), dtype=float)
        base_val = float(np.asarray(explainer.expected_value).reshape(-1)[0])
        raw_preds = np.asarray(model.estimator.predict(features_df), dtype=float)
        day_err = float(np.max(np.abs(sv.sum(axis=1) + base_val - raw_preds)))
        max_additivity_err = max(max_additivity_err, day_err)

        exp = generate_model_explanation(model, fc, hist, d)
        for txt in [exp.daily_summary_text, *[p.summary_text for p in exp.peak_hours]]:
            total_explanations_checked += 1
            try:
                assert_no_technical_jargon(txt)
            except ValueError:
                jargon_leaks += 1

        idx = int(np.argmax(fc.predictions))
        ts = pd.Timestamp(fc.timestamps[idx])
        base_row = features_df.iloc[[idx]].copy()
        orig_pred = float(fc.predictions[idx])
        base_shap = _compute_group_shap_at_row(model, base_row)
        orig_mom_shap = base_shap.get("recent_demand", 0.0) + base_shap.get("weekly_pattern", 0.0)
        orig_cal_shap = base_shap.get("day_type_calendar", 0.0)

        def _eval_history_probe(
            mut_hist: pd.DataFrame,
            *,
            concept_group: str,
            probe_name: str,
            expected_dir: Literal["increase", "decrease"],
            orig_group_shap: float,
            shap_keys: tuple[str, ...],
            _model: HistGBRForecaster = model,
            _ts: pd.Timestamp = ts,
            _origin: pd.Timestamp = origin,
            _orig_pred: float = orig_pred,
            _d: str = d,
        ) -> None:
            assert _model.estimator is not None
            rebuilt = build_features(
                history=mut_hist,
                target_timestamps=pd.DatetimeIndex([_ts]),
                forecast_origin=_origin,
                config=_model.feature_config,
            ).features
            new_pred = float(np.clip(_model.estimator.predict(rebuilt)[0], 0.0, None))
            new_shap_map = _compute_group_shap_at_row(_model, rebuilt)
            new_group_shap = sum(new_shap_map.get(k, 0.0) for k in shap_keys)
            delta_pred = new_pred - _orig_pred
            delta_shap = new_group_shap - orig_group_shap
            obs_dir = (
                "increase"
                if delta_pred > 0.5
                else ("decrease" if delta_pred < -0.5 else "no_change")
            )
            probe_records.append(
                {
                    "date": _d,
                    "timestamp": _ts.strftime("%Y-%m-%d %H:%M"),
                    "concept_group": concept_group,
                    "probe_name": probe_name,
                    "expected_direction": expected_dir,
                    "observed_direction": obs_dir,
                    "conclusive": obs_dir != "no_change",
                    "direction_matched": obs_dir == expected_dir,
                    "shap_delta": round(float(delta_shap), 2),
                    "prediction_delta": round(float(delta_pred), 2),
                }
            )

        win_mask = hist["timestamp"] >= (origin - pd.Timedelta(days=35))
        if win_mask.any():
            for mult, pname, exp_dir in (
                (1.25, "Coherent ridership momentum +25%", "increase"),
                (0.75, "Coherent ridership momentum -25%", "decrease"),
            ):
                mut = hist.copy()
                mut.loc[win_mask, "cnt"] = np.maximum(1.0, mut.loc[win_mask, "cnt"] * mult)
                _eval_history_probe(
                    mut,
                    concept_group="recent_and_weekly_momentum",
                    probe_name=pname,
                    expected_dir=exp_dir,
                    orig_group_shap=orig_mom_shap,
                    shap_keys=("recent_demand", "weekly_pattern"),
                )

        if (
            int(round(float(base_row["workingday"].iloc[0]))) == 1
            and int(round(float(base_row["holiday"].iloc[0]))) == 0
        ):
            mut_cal = base_row.copy()
            mut_cal["holiday"] = 1.0
            mut_cal["workingday"] = 0.0
            new_pred = float(np.clip(model.estimator.predict(mut_cal)[0], 0.0, None))
            new_cal_shap = _compute_group_shap_at_row(model, mut_cal).get("day_type_calendar", 0.0)
            delta_pred = new_pred - orig_pred
            delta_shap = new_cal_shap - orig_cal_shap
            obs_dir = (
                "increase"
                if delta_pred > 0.5
                else ("decrease" if delta_pred < -0.5 else "no_change")
            )
            probe_records.append(
                {
                    "date": d,
                    "timestamp": ts.strftime("%Y-%m-%d %H:%M"),
                    "concept_group": "day_type_calendar",
                    "probe_name": "Commute peak holiday toggle",
                    "expected_direction": "decrease",
                    "observed_direction": obs_dir,
                    "conclusive": obs_dir != "no_change",
                    "direction_matched": obs_dir == "decrease",
                    "shap_delta": round(float(delta_shap), 2),
                    "prediction_delta": round(float(delta_pred), 2),
                }
            )

    conclusive = [r for r in probe_records if r["conclusive"]]
    matched = sum(1 for r in conclusive if r["direction_matched"])
    sign_match_pct = round((matched / len(conclusive) * 100.0) if conclusive else 0.0, 1)
    shap_arr = np.array([r["shap_delta"] for r in probe_records], dtype=float)
    pred_arr = np.array([r["prediction_delta"] for r in probe_records], dtype=float)
    pearson_r = (
        round(float(np.corrcoef(shap_arr, pred_arr)[0, 1]), 4)
        if len(probe_records) >= 2 and np.std(shap_arr) > 0 and np.std(pred_arr) > 0
        else 0.0
    )

    return {
        "evaluated_days": len(test_dates),
        "total_concept_probes": len(probe_records),
        "conclusive_concept_probes": len(conclusive),
        "directional_sign_matches": matched,
        "concept_group_directional_sign_match_pct": sign_match_pct,
        "magnitude_correlation_pearson_r": pearson_r,
        "max_additivity_reconciliation_error": float(f"{max_additivity_err:.3e}"),
        "raw_feature_name_leaks": jargon_leaks,
        "total_explanations_audited": total_explanations_checked,
        "probe_records": probe_records,
    }
