"""FastAPI application factory and lifespan initialization."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from mobility_demand.api.routes import router
from mobility_demand.api.service import MobilityForecastService
from mobility_demand.db.migrate import run_migrations
from mobility_demand.db.repository import ForecastRepository
from mobility_demand.db.session import create_session_factory


def create_app(database_url: str | None = None) -> FastAPI:
    """Construct the FastAPI application wired to ordered DB migrations and repository state."""
    resolved_override = database_url

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        engine = run_migrations(resolved_override)
        session_factory = create_session_factory(engine)
        repo = ForecastRepository(session_factory)
        repo.seed_reference_metadata()
        application.state.db_engine = engine
        application.state.forecast_service = MobilityForecastService(
            repository=repo,
            database_dialect=engine.dialect.name,
        )
        try:
            yield
        finally:
            engine.dispose()

    application = FastAPI(
        title="Mobility Demand Modeling System API",
        version="1.0.0",
        description=(
            "Operational REST backend for city-wide 24-hour bike-share demand forecasts "
            "at origin (D-1) 23:00, calibrated 80% intervals, non-causal explanations, "
            "and hypothetical capacity planning scenarios."
        ),
        lifespan=lifespan,
    )
    application.include_router(router)
    return application


app = create_app()
