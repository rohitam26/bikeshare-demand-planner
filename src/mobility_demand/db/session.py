"""Database engine resolution for Supabase PostgreSQL, local Postgres, or SQLite fallback."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from sqlalchemy import Engine, create_engine, event
from sqlalchemy.orm import Session, sessionmaker

from mobility_demand.config import DEFAULT_CONFIG


def resolve_database_url(database_url: str | None = None) -> str:
    """Resolve database URI cleanly without logging or storing secret credentials."""
    raw = (
        database_url or os.getenv("SUPABASE_DB_URL") or os.getenv("MOBILITY_DATABASE_URL") or ""
    ).strip()
    if not raw:
        db_path = (DEFAULT_CONFIG.artifacts_dir / "local_mobility_dev.db").resolve()
        db_path.parent.mkdir(parents=True, exist_ok=True)
        return f"sqlite:///{db_path.as_posix()}"

    if raw.startswith("postgres://"):
        raw = "postgresql+psycopg://" + raw[len("postgres://") :]
    elif raw.startswith("postgresql://"):
        raw = "postgresql+psycopg://" + raw[len("postgresql://") :]
    return raw


def create_db_engine(database_url: str | None = None) -> Engine:
    """Instantiate a SQLAlchemy engine with safe connection flags per backend."""
    url = resolve_database_url(database_url)
    kwargs: dict[str, Any] = {"pool_pre_ping": True}
    if url.startswith("sqlite"):
        kwargs["connect_args"] = {"check_same_thread": False}
        if not url.endswith(":memory:"):
            sqlite_file = Path(url.replace("sqlite:///", "", 1))
            sqlite_file.parent.mkdir(parents=True, exist_ok=True)
    engine = create_engine(url, **kwargs)

    if url.startswith("sqlite"):

        @event.listens_for(engine, "connect")
        def _set_sqlite_pragma(dbapi_connection: Any, _connection_record: Any) -> None:
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

    return engine


def create_session_factory(engine: Engine) -> sessionmaker[Session]:
    """Return a bound SQLAlchemy sessionmaker with explicit commit lifecycle."""
    return sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)
