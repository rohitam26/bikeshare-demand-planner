"""Ordered migration runner for PostgreSQL (Supabase/local) and SQLite fallback."""

from __future__ import annotations

import logging
from pathlib import Path

import psycopg
from sqlalchemy import Engine

from mobility_demand.config import DEFAULT_CONFIG
from mobility_demand.db.models import Base
from mobility_demand.db.repository import ForecastRepository
from mobility_demand.db.session import (
    create_db_engine,
    create_session_factory,
    resolve_database_url,
)

logger = logging.getLogger(__name__)


def list_sql_migrations(migrations_dir: Path | None = None) -> list[Path]:
    """Return all ordered SQL migrations sorted lexicographically by timestamp prefix."""
    root = migrations_dir or (DEFAULT_CONFIG.project_root / "supabase" / "migrations")
    if not root.exists():
        raise FileNotFoundError(f"Migrations directory not found: {root}")
    return sorted(root.glob("*.sql"))


def run_migrations(database_url: str | None = None) -> Engine:
    """Apply ordered SQL migrations to PostgreSQL or initialize SQLite schema + seed."""
    url = resolve_database_url(database_url)
    migrations = list_sql_migrations()

    if url.startswith("postgresql+psycopg://"):
        psycopg_dsn = url.replace("postgresql+psycopg://", "postgresql://", 1)
        with psycopg.connect(psycopg_dsn, autocommit=True) as conn:
            for sql_file in migrations:
                logger.info("Applying PostgreSQL migration %s...", sql_file.name)
                conn.execute(sql_file.read_text(encoding="utf-8"))
        engine = create_db_engine(url)
    else:
        engine = create_db_engine(url)
        Base.metadata.create_all(engine)
        repo = ForecastRepository(create_session_factory(engine))
        repo.seed_reference_metadata()
    return engine


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    engine = run_migrations()
    print(f"Migrations complete (dialect={engine.dialect.name}).")


if __name__ == "__main__":
    main()
