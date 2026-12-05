"""Ordered migration runner for PostgreSQL (Supabase/local) and SQLite fallback."""

from __future__ import annotations

import logging
from pathlib import Path

import psycopg
from sqlalchemy import Engine, text

from mobility_demand.config import DEFAULT_CONFIG
from mobility_demand.db.models import Base
from mobility_demand.db.repository import ForecastRepository
from mobility_demand.db.session import (
    create_db_engine,
    create_session_factory,
    resolve_database_url,
)

logger = logging.getLogger(__name__)

_SQLITE_COLUMN_UPGRADES: dict[str, list[tuple[str, str]]] = {
    "forecast_runs": [
        ("model_expected_daily_baseline", "FLOAT"),
        ("difference_from_reference", "FLOAT"),
        ("reliability_reasons_json", "JSON DEFAULT '[]' NOT NULL"),
    ],
    "forecast_explanations": [
        ("peak_rank", "SMALLINT"),
        ("peak_predicted_demand", "FLOAT"),
        ("comparable_reference_demand", "FLOAT"),
        ("difference_from_reference", "FLOAT"),
    ],
}


def _upgrade_sqlite_schema(engine: Engine) -> None:
    """Apply additive column migrations cleanly to pre-existing SQLite databases."""
    with engine.begin() as conn:
        for table_name, columns in _SQLITE_COLUMN_UPGRADES.items():
            existing = {
                row[1] for row in conn.execute(text(f"PRAGMA table_info({table_name})")).fetchall()
            }
            for col_name, col_def in columns:
                if col_name not in existing:
                    logger.info("Upgrading SQLite table %s: adding %s", table_name, col_name)
                    conn.execute(text(f"ALTER TABLE {table_name} ADD COLUMN {col_name} {col_def}"))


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
        _upgrade_sqlite_schema(engine)
        repo = ForecastRepository(create_session_factory(engine))
        repo.seed_reference_metadata()
    return engine


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    engine = run_migrations()
    print(f"Migrations complete (dialect={engine.dialect.name}).")


if __name__ == "__main__":
    main()
