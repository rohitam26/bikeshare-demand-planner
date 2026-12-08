"""Typed FastAPI client adapter used by Streamlit instead of direct in-UI ML execution."""

from __future__ import annotations

import os
from typing import Any

import httpx
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from mobility_demand.api.app import create_app
from mobility_demand.explainability.schema import (
    DailyForecastExplanation,
    ExplanationEvidence,
    PeakHourExplanation,
)
from mobility_demand.forecasting.prediction_service import DayForecastPackage
from mobility_demand.models.base import ForecastOutput
from mobility_demand.recommendations.operator_advisor import (
    OperationalReadiness,
    OperationalRecommendation,
    PeakBufferRecommendation,
)
from mobility_demand.uncertainty.calibrator import (
    DayReliabilityAssessment,
    HourlyUncertaintyInterval,
)


class APIServiceUnavailableError(RuntimeError):
    """Raised when the configured FastAPI backend cannot be reached or returns an error."""


def _to_naive_utc_timestamp(raw_iso: str) -> pd.Timestamp:
    ts = pd.Timestamp(raw_iso)
    if ts.tzinfo is not None:
        return ts.tz_convert("UTC").tz_localize(None)
    return ts


def package_from_api_detail(payload: dict[str, Any]) -> DayForecastPackage:
    """Hydrate a domain DayForecastPackage cleanly from a FastAPI ForecastDetailResponse JSON."""
    hourly = sorted(payload["hourly_predictions"], key=lambda row: row["target_hour"])
    timestamps = pd.DatetimeIndex(
        [_to_naive_utc_timestamp(row["target_timestamp"]) for row in hourly]
    )
    predictions = np.array([float(row["predicted_demand"]) for row in hourly], dtype=float)
    origin_ts = _to_naive_utc_timestamp(payload["forecast_origin"])

    forecast = ForecastOutput(
        timestamps=timestamps,
        predictions=predictions,
        forecast_origin=origin_ts,
        model_name=str(payload["model_key"]),
        model_type=str(payload["model_type"]),
        model_version=str(payload["model_version"]),
        inference_runtime_sec=0.0,
        metadata={
            "forecast_id": payload["forecast_id"],
            "idempotency_key": payload["idempotency_key"],
            "deduplicated": payload.get("deduplicated", False),
            "dataset_sha256": payload["dataset_sha256"],
        },
    )

    exp_data = payload["explanations"]
    daily_evidences = [ExplanationEvidence(**ev) for ev in exp_data.get("daily_evidences", [])]
    peak_hours = [
        PeakHourExplanation(
            hour=int(ph["hour"]),
            timestamp=str(ph["timestamp"]),
            predicted_demand=float(ph["predicted_demand"]),
            comparable_reference_demand=float(ph["comparable_reference_demand"]),
            difference_from_reference=float(ph["difference_from_reference"]),
            summary_text=str(ph["summary_text"]),
            evidences=[ExplanationEvidence(**ev) for ev in ph.get("evidences", [])],
        )
        for ph in exp_data.get("peak_hours", [])
    ]
    explanation = DailyForecastExplanation(
        forecast_date=str(exp_data["target_date"]),
        forecast_origin=str(exp_data["forecast_origin"]),
        selected_model=str(exp_data["selected_model"]),
        model_type=str(exp_data["model_type"]),
        predicted_daily_total=float(exp_data["predicted_daily_total"]),
        comparable_reference_total=float(exp_data["comparable_reference_total"]),
        difference_from_reference=float(exp_data["difference_from_reference"]),
        model_expected_daily_baseline=exp_data.get("model_expected_daily_baseline"),
        reconciliation_abs_error=exp_data.get("reconciliation_abs_error"),
        daily_summary_text=str(exp_data["daily_summary_text"]),
        daily_evidences=daily_evidences,
        peak_hours=peak_hours,
        non_causal_disclaimer=str(exp_data["non_causal_disclaimer"]),
    )

    rel_data = payload["reliability"]
    reliability = DayReliabilityAssessment(
        forecast_date=str(payload["target_date"]),
        forecast_origin=str(exp_data["forecast_origin"]),
        reliability_level=str(rel_data["reliability_level"]),
        is_unusual_day=bool(rel_data["is_unusual_day"]),
        reasons=list(rel_data.get("reasons", [])),
        operator_message=str(rel_data["operator_message"]),
        calibration_empirical_coverage_80=float(rel_data["calibration_empirical_coverage_80"]),
        hourly_intervals=[
            HourlyUncertaintyInterval(
                hour=int(row["target_hour"]),
                lower_80=float(row["lower_80"]),
                upper_80=float(row["upper_80"]),
                expected_abs_error=float(row["expected_abs_error"]),
            )
            for row in hourly
        ],
    )

    rec_data = payload["recommendation"]
    readiness_obj = (
        OperationalReadiness(**rec_data["readiness"]) if rec_data.get("readiness") else None
    )
    peak_buffers = [PeakBufferRecommendation(**pb) for pb in rec_data.get("peak_buffers", [])]
    recommendation = OperationalRecommendation(
        forecast_date=str(rec_data["forecast_date"]),
        selected_model=str(rec_data["selected_model"]),
        peak_windows=list(rec_data.get("peak_windows", [])),
        preparation_windows=list(rec_data.get("preparation_windows", [])),
        redistribution_windows=list(rec_data.get("redistribution_windows", [])),
        action_items=list(rec_data.get("action_items", [])),
        readiness=readiness_obj,
        peak_buffers=peak_buffers,
        buffer_heuristic_disclaimer=str(rec_data.get("buffer_heuristic_disclaimer", "")),
        scope_limitation=str(rec_data["scope_limitation"]),
    )

    actual_hourly = {
        int(row["target_hour"]): float(row["actual_demand"])
        for row in hourly
        if row.get("actual_demand") is not None
    }

    return DayForecastPackage(
        forecast=forecast,
        explanation=explanation,
        reliability=reliability,
        recommendation=recommendation,
        perturbation_validation=None,
        actual_hourly=actual_hourly,
    )


class MobilityAPIClient:
    """Client wrapper talking to FastAPI over HTTP or in-process ASGI TestClient."""

    def __init__(self, base_url: str | None = None, database_url: str | None = None) -> None:
        self._explicit_base_url = base_url is not None
        self._database_url = database_url
        env_url = (
            base_url if base_url is not None else os.getenv("MOBILITY_API_BASE_URL", "")
        ).strip()
        self.base_url = env_url
        self._http_client: httpx.Client | None = None
        self._test_client: TestClient | None = None

        if self.base_url:
            self._http_client = httpx.Client(base_url=self.base_url, timeout=30.0)
            self.transport_mode = f"http ({self.base_url})"
        else:
            app = create_app(database_url=database_url)
            self._test_client = TestClient(app)
            self._test_client.__enter__()
            self.transport_mode = "in-process FastAPI ASGI"

    def close(self) -> None:
        if self._http_client is not None:
            self._http_client.close()
        if self._test_client is not None:
            self._test_client.__exit__(None, None, None)

    def _activate_inprocess_fallback(self) -> TestClient:
        if self._test_client is None:
            app = create_app(database_url=self._database_url)
            self._test_client = TestClient(app)
            self._test_client.__enter__()
            self.transport_mode = "in-process FastAPI ASGI (fallback)"
        return self._test_client

    def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        try:
            if self._http_client is not None:
                try:
                    resp = self._http_client.request(method, path, **kwargs)
                except httpx.ConnectError:
                    if self._explicit_base_url:
                        raise
                    client = self._activate_inprocess_fallback()
                    resp = client.request(method, path, **kwargs)
            else:
                assert self._test_client is not None
                resp = self._test_client.request(method, path, **kwargs)
        except httpx.HTTPError as exc:
            raise APIServiceUnavailableError(
                f"FastAPI backend at {self.base_url or 'ASGI'} is unreachable: {exc}"
            ) from exc

        if resp.status_code >= 400:
            try:
                detail = resp.json().get("detail", resp.text)
            except Exception:
                detail = resp.text
            raise APIServiceUnavailableError(
                f"API request {method} {path} failed ({resp.status_code}): {detail}"
            )
        return resp.json()

    def get_health(self) -> dict[str, Any]:
        return self._request("GET", "/health")

    def list_models(self) -> dict[str, Any]:
        return self._request("GET", "/models")

    def create_forecast(
        self, target_date: str, model_key: str, *, include_actuals: bool = True
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            "/forecasts",
            json={
                "target_date": target_date,
                "model_key": model_key,
                "include_actuals": include_actuals,
            },
        )

    def list_forecasts(self, limit: int = 20) -> dict[str, Any]:
        return self._request("GET", "/forecasts", params={"limit": limit})

    def list_scenarios(
        self, *, base_forecast_run_id: str | None = None, limit: int = 20
    ) -> dict[str, Any]:
        params: dict[str, Any] = {"limit": limit}
        if base_forecast_run_id:
            params["base_forecast_run_id"] = base_forecast_run_id
        return self._request("GET", "/scenarios", params=params)

    def run_perturbations(
        self,
        *,
        forecast_id: str,
        factor: str = "lag_168h",
        shift_pct: float = 25.0,
        target_hour: int | None = None,
        schedule_override: str = "keep",
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "factor": factor,
            "shift_pct": shift_pct,
            "schedule_override": schedule_override,
        }
        if target_hour is not None:
            payload["target_hour"] = target_hour
        return self._request("POST", f"/forecasts/{forecast_id}/perturbations", json=payload)

    def create_scenario(
        self,
        *,
        base_forecast_run_id: str,
        scenario_name: str,
        demand_multiplier: float,
        fleet_capacity: int,
        notes: str = "",
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            "/scenarios",
            json={
                "base_forecast_run_id": base_forecast_run_id,
                "scenario_name": scenario_name,
                "demand_multiplier": demand_multiplier,
                "fleet_capacity": fleet_capacity,
                "notes": notes,
            },
        )
