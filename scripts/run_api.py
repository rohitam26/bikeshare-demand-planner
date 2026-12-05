"""Local launcher for the FastAPI forecasting backend."""

from __future__ import annotations

import os

import uvicorn


def main() -> None:
    host = os.getenv("MOBILITY_API_HOST", "127.0.0.1")
    port = int(os.getenv("MOBILITY_API_PORT", "8000"))
    uvicorn.run(
        "mobility_demand.api.app:app",
        host=host,
        port=port,
        reload=False,
        log_level=os.getenv("MOBILITY_LOG_LEVEL", "info").lower(),
    )


if __name__ == "__main__":
    main()
