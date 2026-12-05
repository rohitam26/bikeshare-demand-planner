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
from mobility_demand.config import DEFAULT_CONFIG
from mobility_demand.features.contract import LeakageError

_APP_DIR = str(DEFAULT_CONFIG.project_root / "app")
if _APP_DIR not in sys.path:
    sys.path.insert(0, _APP_DIR)

from components.api_client import (  # noqa: E402
    APIServiceUnavailableError,
    MobilityAPIClient,
    package_from_api_detail,
)


@pytest.fixture()
def api_client(tmp_path: Path) -> TestClient:
    db_path = tmp_path / "api_integration.db"
    app = create_app(database_url=f"sqlite:///{db_path.as_posix()}")
    with TestClient(app) as client:
        yield client


def test_health_and_models_catalog(api_client: TestClient) -> None:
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
    assert keys["hist_gradient_boosting"]["holdout_mae"] == pytest.approx(41.1099)
    assert keys["hist_gradient_boosting"]["holdout_rmse"] == pytest.approx(68.2840)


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


def test_openapi_declares_expected_routes() -> None:
    route_paths = {getattr(r, "path", "") for r in api_router.routes}
    assert {
        "/health",
        "/models",
        "/forecasts",
        "/forecasts/{forecast_id}",
        "/forecasts/{forecast_id}/explanations",
        "/scenarios",
        "/scenarios/{scenario_id}",
    }.issubset(route_paths)
