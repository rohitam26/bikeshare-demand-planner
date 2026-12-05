"""HTTP routes for the Mobility Demand Forecasting & Planning API."""

from __future__ import annotations

import logging
from datetime import date
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response, status

from mobility_demand.api.schemas import (
    CreateForecastRequest,
    CreateScenarioRequest,
    ForecastDetailResponse,
    ForecastExplanationsResponse,
    ForecastListResponse,
    HealthResponse,
    ModelCatalogResponse,
    PerturbationRequest,
    PerturbationValidationResponse,
    ScenarioListResponse,
    ScenarioResponse,
)
from mobility_demand.api.service import (
    InvalidForecastRequestError,
    MobilityForecastService,
    ResourceNotFoundError,
)
from mobility_demand.features.contract import LeakageError

logger = logging.getLogger(__name__)
router = APIRouter()


def get_service(request: Request) -> MobilityForecastService:
    """Retrieve initialized MobilityForecastService from FastAPI application state."""
    service: MobilityForecastService | None = getattr(request.app.state, "forecast_service", None)
    if service is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Forecast service is not initialized.",
        )
    return service


ServiceDep = Annotated[MobilityForecastService, Depends(get_service)]


@router.get("/health", response_model=HealthResponse, tags=["System"])
def health_check(service: ServiceDep) -> HealthResponse:
    """Verify API readiness, database connection status, and forecast origin contract."""
    return service.get_health()


@router.get("/models", response_model=ModelCatalogResponse, tags=["Models"])
def list_models(service: ServiceDep) -> ModelCatalogResponse:
    """List registered models, holdout benchmark metrics, and selected best model."""
    return service.list_models()


@router.post(
    "/forecasts",
    response_model=ForecastDetailResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["Forecasts"],
)
def create_forecast(
    payload: CreateForecastRequest,
    response: Response,
    service: ServiceDep,
) -> ForecastDetailResponse:
    """Generate and persist a 24-hour forecast from origin (D-1) 23:00 with idempotency support."""
    try:
        detail, deduplicated = service.create_or_get_forecast(payload)
        if deduplicated:
            response.status_code = status.HTTP_200_OK
        return detail
    except (InvalidForecastRequestError, LeakageError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Unable to generate or persist forecast cleanly.",
        ) from exc


@router.get("/forecasts", response_model=ForecastListResponse, tags=["Forecasts"])
def list_forecasts(
    service: ServiceDep,
    target_date: Annotated[
        date | None, Query(description="Filter by target date YYYY-MM-DD")
    ] = None,
    model_key: Annotated[str | None, Query(description="Filter by model key")] = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> ForecastListResponse:
    """List persisted forecast runs ordered newest-first."""
    return service.list_forecasts(
        target_date=target_date, model_key=model_key, limit=limit, offset=offset
    )


@router.get("/forecasts/{forecast_id}", response_model=ForecastDetailResponse, tags=["Forecasts"])
def get_forecast_by_id(
    forecast_id: str,
    service: ServiceDep,
) -> ForecastDetailResponse:
    """Fetch a persisted forecast run including 24 hourly bands, reliability, and advice."""
    try:
        return service.get_forecast_detail(forecast_id)
    except ResourceNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.get(
    "/forecasts/{forecast_id}/explanations",
    response_model=ForecastExplanationsResponse,
    tags=["Explanations"],
)
def get_forecast_explanations(
    forecast_id: str,
    service: ServiceDep,
) -> ForecastExplanationsResponse:
    """Return daily and peak-hour non-causal statistical explanations for a persisted forecast."""
    try:
        return service.get_explanations(forecast_id)
    except ResourceNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.post(
    "/forecasts/{forecast_id}/perturbations",
    response_model=PerturbationValidationResponse,
    tags=["Explanations"],
)
def run_forecast_perturbations(
    forecast_id: str,
    payload: PerturbationRequest,
    service: ServiceDep,
) -> PerturbationValidationResponse:
    """Run history-consistent model-specific counterfactual perturbations strictly prior to origin."""
    try:
        return service.run_perturbations(forecast_id, payload)
    except ResourceNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except (InvalidForecastRequestError, LeakageError, ValueError) as exc:
        logger.warning("Rejected invalid perturbation on %s: %s", forecast_id, exc)
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc


@router.get(
    "/scenarios",
    response_model=ScenarioListResponse,
    tags=["Planning Scenarios"],
)
def list_planning_scenarios(
    service: ServiceDep,
    base_forecast_run_id: Annotated[
        str | None, Query(description="Filter scenarios by base forecast run ID")
    ] = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
) -> ScenarioListResponse:
    """List persisted hypothetical planning scenarios ordered newest-first."""
    return service.list_scenarios(base_forecast_run_id=base_forecast_run_id, limit=limit)


@router.post(
    "/scenarios",
    response_model=ScenarioResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["Planning Scenarios"],
)
def create_planning_scenario(
    payload: CreateScenarioRequest,
    service: ServiceDep,
) -> ScenarioResponse:
    """Persist a hypothetical capacity planning stress-test linked to a forecast run."""
    try:
        return service.create_scenario(payload)
    except ResourceNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.get(
    "/scenarios/{scenario_id}",
    response_model=ScenarioResponse,
    tags=["Planning Scenarios"],
)
def get_planning_scenario(
    scenario_id: str,
    service: ServiceDep,
) -> ScenarioResponse:
    """Retrieve a persisted hypothetical planning scenario by ID."""
    try:
        return service.get_scenario(scenario_id)
    except ResourceNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
