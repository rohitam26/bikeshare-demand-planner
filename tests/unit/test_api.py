"""FastAPI endpoint integration tests covering persistence, idempotency, parity, and errors."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from mobility_demand.api.app import create_app
from mobility_demand.api.routes import router as api_router
from mobility_demand.api.service import (
    _load_cached_perturbation_suite,
    _load_cached_row_shap,
    _load_fitted_model_and_forecast,
)
from mobility_demand.config import DEFAULT_CONFIG
from mobility_demand.features.contract import LeakageError
from mobility_demand.uncertainty import ResidualCalibrator

_APP_DIR = str(DEFAULT_CONFIG.project_root / "app")
if _APP_DIR not in sys.path:
    sys.path.insert(0, _APP_DIR)

from components.api_client import (  # noqa: E402
    APIServiceUnavailableError,
    MobilityAPIClient,
    package_from_api_detail,
)

_DATA_AVAILABLE = (DEFAULT_CONFIG.data_raw_dir / "hour.csv").exists() and (
    DEFAULT_CONFIG.artifacts_dir / "evaluation" / "pretest_residual_calibrator.joblib"
).exists()


def _make_ci_hourly_df() -> pd.DataFrame:
    from mobility_demand.features.calendar import KNOWN_US_HOLIDAYS_2011_2012

    ts = pd.date_range("2012-09-03 00:00:00", "2012-12-31 23:00:00", freq="1h")
    hrs = ts.hour.to_numpy()
    is_hol = ts.strftime("%Y-%m-%d").isin(KNOWN_US_HOLIDAYS_2011_2012)
    is_wd = ((ts.day_of_week < 5) & (~is_hol)).astype(int)
    cnt = np.where(
        is_wd == 1,
        30.0 + 280.0 * np.exp(-((hrs - 8) ** 2) / 3.0) + 340.0 * np.exp(-((hrs - 17) ** 2) / 3.5),
        20.0 + 180.0 * np.exp(-((hrs - 13) ** 2) / 8.0),
    )
    return pd.DataFrame({"timestamp": ts, "cnt": np.round(cnt, 1)})


def _make_ci_calibrator() -> ResidualCalibrator:
    return ResidualCalibrator(
        q10_by_hour={h: -25.0 for h in range(24)},
        q90_by_hour={h: 25.0 for h in range(24)},
        mae_by_hour={h: 15.0 for h in range(24)},
        global_q10=-25.0,
        global_q90=25.0,
        global_mae=15.0,
        empirical_coverage_80=0.80,
        calibration_rows=100,
    )


@pytest.fixture()
def api_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    if not _DATA_AVAILABLE:
        import mobility_demand.api.service as api_svc

        monkeypatch.setattr(api_svc, "_load_cached_hourly_dataframe", _make_ci_hourly_df)
        monkeypatch.setattr(api_svc, "_load_verified_calibrator", _make_ci_calibrator)
        _load_fitted_model_and_forecast.cache_clear()
        _load_cached_row_shap.cache_clear()
        _load_cached_perturbation_suite.cache_clear()

    db_path = tmp_path / "api_integration.db"
    app = create_app(database_url=f"sqlite:///{db_path.as_posix()}")
    try:
        with TestClient(app) as client:
            yield client
    finally:
        if not _DATA_AVAILABLE:
            _load_fitted_model_and_forecast.cache_clear()
            _load_cached_row_shap.cache_clear()
            _load_cached_perturbation_suite.cache_clear()


def test_health_and_models_catalog(api_client: TestClient) -> None:
    assert api_client.app.title == "Bike-Share Demand Planner API"
    health_resp = api_client.get("/health")
    assert health_resp.status_code == 200
    health = health_resp.json()
    assert health["status"] == "ok"
    assert health["database_connected"] is True
    assert health["model_count"] == 3
    assert health["selected_model_key"] == "hist_gradient_boosting"
    assert health["forecast_origin_contract"] == "(D-1) 23:00"

    models_resp = api_client.get("/models")
    assert models_resp.status_code == 200
    models_payload = models_resp.json()
    assert models_payload["selected_model_key"] == "hist_gradient_boosting"
    keys = {m["model_key"]: m for m in models_payload["models"]}
    assert set(keys) == {
        "hist_gradient_boosting",
        "seasonal_naive_weekly",
        "classical_mstl_arima",
    }
    assert keys["hist_gradient_boosting"]["holdout_mae"] == pytest.approx(39.9218)
    assert keys["hist_gradient_boosting"]["holdout_rmse"] == pytest.approx(65.4056)


def test_forecast_lifecycle_idempotency_and_holdout_parity(api_client: TestClient) -> None:
    create_resp = api_client.post(
        "/forecasts",
        json={"target_date": "2012-12-04", "model_key": "hist_gradient_boosting"},
    )
    assert create_resp.status_code == 201
    created = create_resp.json()
    assert created["deduplicated"] is False
    assert len(created["hourly_predictions"]) == 24
    assert all(p["upper_80"] >= p["lower_80"] for p in created["hourly_predictions"])
    assert all(p["actual_demand"] is not None for p in created["hourly_predictions"])

    # Verify numerical parity against the frozen 28-day holdout artifact for 2012-12-04
    holdout_parquet = DEFAULT_CONFIG.artifacts_dir / "evaluation" / "test_predictions_28d.parquet"
    if holdout_parquet.exists():
        parq = pd.read_parquet(holdout_parquet)
        sub = parq[
            (parq["model_name"] == "hist_gradient_boosting")
            & (parq["forecast_date"].astype(str) == "2012-12-04")
        ].sort_values("target_hour")
        api_preds = np.array([p["predicted_demand"] for p in created["hourly_predictions"]])
        np.testing.assert_allclose(api_preds, sub["predicted_demand"].to_numpy(), atol=0.05)

    # Identical request returns persisted record idempotently with 200 OK
    dedup_resp = api_client.post(
        "/forecasts",
        json={"target_date": "2012-12-04", "model_key": "hist_gradient_boosting"},
    )
    assert dedup_resp.status_code == 200
    dedup = dedup_resp.json()
    assert dedup["deduplicated"] is True
    assert dedup["forecast_id"] == created["forecast_id"]

    # Listing & single GET endpoints reflect the persisted run cleanly
    list_resp = api_client.get(
        "/forecasts", params={"target_date": "2012-12-04", "model_key": "hist_gradient_boosting"}
    )
    assert list_resp.status_code == 200
    assert list_resp.json()["total_returned"] == 1
    assert list_resp.json()["items"][0]["forecast_id"] == created["forecast_id"]

    get_resp = api_client.get(f"/forecasts/{created['forecast_id']}")
    assert get_resp.status_code == 200
    assert get_resp.json()["forecast_id"] == created["forecast_id"]

    # Explanations endpoint returns non-causal narrative and operational advice
    exp_resp = api_client.get(f"/forecasts/{created['forecast_id']}/explanations")
    assert exp_resp.status_code == 200
    exp = exp_resp.json()
    assert "statistical attribution" in exp["non_causal_disclaimer"].lower()
    assert "target-day weather" not in exp["daily_summary_text"].lower()
    assert len(exp["peak_hours"]) == 3

    # Hydrating Domain DayForecastPackage from JSON succeeds cleanly
    hydrated = package_from_api_detail(created)
    assert hydrated.explanation.forecast_date == "2012-12-04"
    assert len(hydrated.actual_hourly) == 24
    assert len(hydrated.recommendation.action_items) >= 1
    assert hydrated.recommendation.readiness is not None
    assert hydrated.recommendation.readiness.status in {
        "AUTO-DISPATCH READY",
        "HUMAN DISPATCH REVIEW REQUIRED",
    }
    assert len(hydrated.recommendation.peak_buffers) == 3


def test_scenarios_and_error_contracts(
    api_client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    forecast = api_client.post(
        "/forecasts",
        json={"target_date": "2012-12-25", "model_key": "hist_gradient_boosting"},
    ).json()
    assert forecast["reliability"]["is_unusual_day"] is True

    sc_resp = api_client.post(
        "/scenarios",
        json={
            "base_forecast_run_id": forecast["forecast_id"],
            "scenario_name": "Holiday Reduced Fleet Check",
            "demand_multiplier": 1.25,
            "fleet_capacity": 800,
            "notes": "API unit test scenario",
        },
    )
    assert sc_resp.status_code == 201
    scenario = sc_resp.json()
    assert scenario["is_hypothetical"] is True
    assert scenario["adjusted_daily_total"] == pytest.approx(
        round(sum(p["predicted_demand"] * 1.25 for p in forecast["hourly_predictions"]), 2),
        abs=0.1,
    )

    get_sc = api_client.get(f"/scenarios/{scenario['scenario_id']}")
    assert get_sc.status_code == 200
    assert get_sc.json()["scenario_name"] == "Holiday Reduced Fleet Check"

    list_sc = api_client.get("/scenarios", params={"base_forecast_run_id": forecast["forecast_id"]})
    assert list_sc.status_code == 200
    assert list_sc.json()["total_returned"] == 1
    assert list_sc.json()["items"][0]["scenario_id"] == scenario["scenario_id"]

    # Unknown resources return 404
    assert api_client.get("/forecasts/nonexistent-id").status_code == 404
    assert api_client.get("/forecasts/nonexistent-id/explanations").status_code == 404
    assert api_client.get("/scenarios/nonexistent-id").status_code == 404
    assert (
        api_client.post(
            "/scenarios",
            json={
                "base_forecast_run_id": "nonexistent-id",
                "scenario_name": "Missing Base",
                "demand_multiplier": 1.0,
                "fleet_capacity": 500,
            },
        ).status_code
        == 404
    )

    # Unknown model returns 422
    bad_model = api_client.post(
        "/forecasts",
        json={"target_date": "2012-12-04", "model_key": "unknown_model"},
    )
    assert bad_model.status_code == 422

    # Simulated LeakageError propagates as HTTP 422 cleanly
    service = api_client.app.state.forecast_service

    def _raise_leakage(*_args: object, **_kwargs: object) -> object:
        raise LeakageError("Simulated target-day weather column detected.")

    monkeypatch.setattr(service, "create_or_get_forecast", _raise_leakage)
    leak_resp = api_client.post(
        "/forecasts",
        json={"target_date": "2012-12-06", "model_key": "hist_gradient_boosting"},
    )
    assert leak_resp.status_code == 422
    assert "Leakage" in leak_resp.json()["detail"] or "weather" in leak_resp.json()["detail"]


def test_api_client_asgi_and_unreachable_http(tmp_path: Path) -> None:
    db_path = tmp_path / "client_asgi.db"
    client = MobilityAPIClient(base_url="", database_url=f"sqlite:///{db_path.as_posix()}")
    try:
        health = client.get_health()
        assert health["status"] == "ok"
        assert len(client.list_models()["models"]) == 3
    finally:
        client.close()

    # Pointing explicitly to an unbound port raises structured APIServiceUnavailableError
    unreachable = MobilityAPIClient(base_url="http://127.0.0.1:59999")
    try:
        with pytest.raises(APIServiceUnavailableError):
            unreachable.get_health()
    finally:
        unreachable.close()


def test_api_client_auto_fallback_from_env_connect_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When base_url is omitted, an unreachable MOBILITY_API_BASE_URL auto-falls back in-process."""
    db_path = tmp_path / "client_env_fallback.db"
    monkeypatch.setenv("MOBILITY_API_BASE_URL", "http://127.0.0.1:59999")
    client = MobilityAPIClient(database_url=f"sqlite:///{db_path.as_posix()}")
    try:
        health = client.get_health()
        assert health["status"] == "ok"
        assert len(client.list_models()["models"]) == 3
    finally:
        client.close()


def test_openapi_declares_expected_routes() -> None:
    route_paths = {getattr(r, "path", "") for r in api_router.routes}
    assert {
        "/health",
        "/models",
        "/forecasts",
        "/forecasts/{forecast_id}",
        "/forecasts/{forecast_id}/explanations",
        "/forecasts/{forecast_id}/perturbations",
        "/scenarios",
        "/scenarios/{scenario_id}",
    }.issubset(route_paths)


def test_ex01_explanation_persistence_parity(api_client: TestClient) -> None:
    """Reloaded DB explanations must preserve exact baselines and comparable references (EX-01)."""
    import joblib

    from mobility_demand.data.loader import load_hourly_data
    from mobility_demand.forecasting.prediction_service import (
        build_selectable_model,
        create_forecast_package_for_day,
    )

    resp = api_client.post(
        "/forecasts",
        json={"target_date": "2012-12-04", "model_key": "hist_gradient_boosting"},
    )
    assert resp.status_code in (200, 201)
    detail = resp.json()
    reloaded = api_client.get(f"/forecasts/{detail['forecast_id']}/explanations")
    assert reloaded.status_code == 200
    exp_json = reloaded.json()

    # Compare directly against the authoritative domain computation
    if _DATA_AVAILABLE:
        cal = joblib.load(
            DEFAULT_CONFIG.artifacts_dir / "evaluation" / "pretest_residual_calibrator.joblib"
        )
        full_df = load_hourly_data()
    else:
        cal = _make_ci_calibrator()
        full_df = _make_ci_hourly_df()
    domain_pkg = create_forecast_package_for_day(
        full_df=full_df,
        target_date="2012-12-04",
        model=build_selectable_model("hist_gradient_boosting", random_seed=42),
        calibrator=cal,
        include_actuals=True,
    )
    d_exp = domain_pkg.explanation

    assert exp_json["predicted_daily_total"] == pytest.approx(d_exp.predicted_daily_total, abs=1e-4)
    assert exp_json["comparable_reference_total"] == pytest.approx(
        d_exp.comparable_reference_total, abs=1e-4
    )
    assert exp_json["difference_from_reference"] == pytest.approx(
        d_exp.difference_from_reference, abs=1e-4
    )
    assert exp_json["model_expected_daily_baseline"] == pytest.approx(
        d_exp.model_expected_daily_baseline, abs=1e-4
    )

    # Peak order, predicted values, comparable historical values & diffs must match identically
    assert len(exp_json["peak_hours"]) == len(d_exp.peak_hours) == 3
    for api_peak, dom_peak in zip(exp_json["peak_hours"], d_exp.peak_hours, strict=True):
        assert api_peak["hour"] == dom_peak.hour
        assert api_peak["predicted_demand"] == pytest.approx(dom_peak.predicted_demand, abs=1e-4)
        assert api_peak["comparable_reference_demand"] == pytest.approx(
            dom_peak.comparable_reference_demand, abs=1e-4
        )
        assert api_peak["difference_from_reference"] == pytest.approx(
            dom_peak.difference_from_reference, abs=1e-4
        )

    # Hydrated DayForecastPackage preserves exact values too
    hydrated = package_from_api_detail(api_client.get(f"/forecasts/{detail['forecast_id']}").json())
    assert hydrated.explanation.model_expected_daily_baseline == pytest.approx(
        d_exp.model_expected_daily_baseline, abs=1e-4
    )
    assert hydrated.explanation.peak_hours[0].comparable_reference_demand == pytest.approx(
        d_exp.peak_hours[0].comparable_reference_demand, abs=1e-4
    )


def test_ex02_perturbations_across_all_models_and_leakage_guards(api_client: TestClient) -> None:
    """Verify POST /forecasts/{id}/perturbations for all 3 models & leakage rejections (EX-02)."""
    run_ids: dict[str, str] = {}
    for m_key in ("hist_gradient_boosting", "seasonal_naive_weekly", "classical_mstl_arima"):
        r = api_client.post(
            "/forecasts",
            json={"target_date": "2012-12-04", "model_key": m_key},
        )
        assert r.status_code in (200, 201)
        run_ids[m_key] = r.json()["forecast_id"]

    # 1. HistGBR history-consistent lag_168h + full 4-way suite
    p_gbr = api_client.post(
        f"/forecasts/{run_ids['hist_gradient_boosting']}/perturbations",
        json={"factor": "lag_168h", "shift_pct": 25.0},
    )
    assert p_gbr.status_code == 200
    gbr_data = p_gbr.json()
    assert gbr_data["total_checks"] >= 5
    assert gbr_data["live_probe"]["expected_direction"] == "increase"
    assert gbr_data["live_probe"]["original_shap_contribution"] is not None
    assert "TreeSHAP" in gbr_data["live_probe"]["cited_explanation_factor"]
    assert gbr_data["live_probe"]["agreement_with_explanation"].startswith(
        ("Agrees", "Disagrees", "Inconclusive")
    )

    # 1b. Trailing 7-day scaling passes on 2012-12-04 under TUNE-R5 and preserves FAIL honestly on 2012-12-14
    p_gbr_7d = api_client.post(
        f"/forecasts/{run_ids['hist_gradient_boosting']}/perturbations",
        json={"factor": "recent_7d_mean", "shift_pct": 25.0},
    )
    assert p_gbr_7d.status_code == 200
    if _DATA_AVAILABLE:
        assert p_gbr_7d.json()["live_probe"]["status"] == "PASS"
        assert "Agrees" in p_gbr_7d.json()["live_probe"]["agreement_with_explanation"]
        r_14 = api_client.post(
            "/forecasts",
            json={"target_date": "2012-12-14", "model_key": "hist_gradient_boosting"},
        )
        assert r_14.status_code in (200, 201)
        p_14_fail = api_client.post(
            f"/forecasts/{r_14.json()['forecast_id']}/perturbations",
            json={"factor": "recent_7d_mean", "shift_pct": 25.0},
        )
        assert p_14_fail.status_code == 200
        assert p_14_fail.json()["live_probe"]["status"] == "FAIL"
        assert "Disagrees" in p_14_fail.json()["live_probe"]["agreement_with_explanation"]
    else:
        assert p_gbr_7d.json()["live_probe"]["status"] in {"PASS", "FAIL", "INCONCLUSIVE"}

    # 2. Seasonal Naive exact lookup sensitivity vs holiday insensitivity
    p_naive = api_client.post(
        f"/forecasts/{run_ids['seasonal_naive_weekly']}/perturbations",
        json={"factor": "lag_168h", "shift_pct": -20.0},
    )
    assert p_naive.status_code == 200
    assert p_naive.json()["live_probe"]["prediction_delta"] < 0.0
    assert "Agrees" in p_naive.json()["live_probe"]["agreement_with_explanation"]
    p_naive_hol = api_client.post(
        f"/forecasts/{run_ids['seasonal_naive_weekly']}/perturbations",
        json={"factor": "holiday", "shift_pct": 0.0},
    )
    assert p_naive_hol.status_code == 200
    assert p_naive_hol.json()["live_probe"]["status"] == "INCONCLUSIVE"
    assert "Inconclusive" in p_naive_hol.json()["live_probe"]["agreement_with_explanation"]

    # 3. Classical MSTL+ARIMA refit sensitivity
    p_cls = api_client.post(
        f"/forecasts/{run_ids['classical_mstl_arima']}/perturbations",
        json={"factor": "recent_7d_mean", "shift_pct": 25.0},
    )
    assert p_cls.status_code == 200
    assert p_cls.json()["model_key"] == "classical_mstl_arima"

    # 4. Forbidden target-day columns rejected cleanly with HTTP 422
    for forbidden_col in ("temp", "hum", "weathersit", "cnt", "actual_demand"):
        bad = api_client.post(
            f"/forecasts/{run_ids['hist_gradient_boosting']}/perturbations",
            json={"factor": forbidden_col, "shift_pct": 10.0},
        )
        assert bad.status_code == 422

    # 5. Missing forecast or unsupported factor error handling
    assert (
        api_client.post(
            "/forecasts/nonexistent-id/perturbations",
            json={"factor": "lag_168h", "shift_pct": 10.0},
        ).status_code
        == 404
    )
    assert (
        api_client.post(
            f"/forecasts/{run_ids['hist_gradient_boosting']}/perturbations",
            json={"factor": "bogus_factor", "shift_pct": 10.0},
        ).status_code
        == 422
    )


def test_coherent_momentum_schedule_override_and_baseline_zero_invariance(
    api_client: TestClient,
) -> None:
    root = DEFAULT_CONFIG.project_root
    hgb = api_client.post(
        "/forecasts",
        json={"target_date": "2012-12-04", "model_key": "hist_gradient_boosting"},
    ).json()
    naive = api_client.post(
        "/forecasts",
        json={"target_date": "2012-12-04", "model_key": "seasonal_naive_weekly"},
    ).json()

    resp_hgb = api_client.post(
        f"/forecasts/{hgb['forecast_id']}/perturbations",
        json={
            "factor": "coherent_momentum",
            "shift_pct": 20.0,
            "schedule_override": "simulate_holiday",
        },
    )
    assert resp_hgb.status_code == 200
    body_hgb = resp_hgb.json()
    assert len(body_hgb["original_24h"]) == 24
    assert len(body_hgb["perturbed_24h"]) == 24
    assert body_hgb["original_daily_total"] > 0.0
    assert body_hgb["schedule_override"] == "simulate_holiday"

    # When shift_pct == 0 and schedule_override == 'simulate_holiday', HistGBR must cite holiday schedule
    resp_hgb_cal = api_client.post(
        f"/forecasts/{hgb['forecast_id']}/perturbations",
        json={
            "factor": "coherent_momentum",
            "shift_pct": 0.0,
            "schedule_override": "simulate_holiday",
        },
    )
    assert resp_hgb_cal.status_code == 200
    body_hgb_cal = resp_hgb_cal.json()
    assert (
        "Day of week and holiday schedule" in body_hgb_cal["live_probe"]["cited_explanation_factor"]
    )
    assert body_hgb_cal["daily_delta"] < 0.0

    # Switching to Seasonal Naive with calendar holiday override must change forecast by +0 bikes
    resp_naive = api_client.post(
        f"/forecasts/{naive['forecast_id']}/perturbations",
        json={
            "factor": "coherent_momentum",
            "shift_pct": 0.0,
            "schedule_override": "simulate_holiday",
        },
    )
    assert resp_naive.status_code == 200
    body_naive = resp_naive.json()
    assert body_naive["daily_delta"] == 0.0
    assert body_naive["original_24h"] == body_naive["perturbed_24h"]
    assert body_naive["live_probe"]["prediction_delta"] == 0.0
    assert body_naive["live_probe"]["status"] == "INCONCLUSIVE"

    # Verify generated weather ablation, trust metrics, and 1-page PDF artifacts
    if (root / "reports" / "weather_ablation.csv").exists():
        import json as _json

        import pandas as _pd

        wx_df = _pd.read_csv(root / "reports" / "weather_ablation.csv")
        assert set(wx_df["regime_id"]) == {"Regime A", "Regime B1", "Regime B2", "Regime C"}
        ev = _json.loads(
            (root / "reports" / "explanation_validation.json").read_text(encoding="utf-8")
        )
        assert "trust_metrics_28d" in ev
        assert ev["trust_metrics_28d"]["raw_feature_name_leaks"] == 0
        assert (root / "writeup.pdf").exists()


def test_docker_and_compose_configuration_valid() -> None:
    import yaml

    root = DEFAULT_CONFIG.project_root
    dockerfile = (root / "Dockerfile").read_text(encoding="utf-8")
    assert "EXPOSE 8000 8501" in dockerfile
    assert "HEALTHCHECK" in dockerfile

    compose = yaml.safe_load((root / "docker-compose.yml").read_text(encoding="utf-8"))
    assert set(compose["services"]) == {"db", "api", "web"}
    assert "healthcheck" in compose["services"]["db"]
    assert "healthcheck" in compose["services"]["api"]
    assert "healthcheck" in compose["services"]["web"]
    assert compose["services"]["web"]["environment"]["MOBILITY_API_BASE_URL"] == "http://api:8000"
