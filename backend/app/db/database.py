"""PostgreSQL SQLAlchemy 2.0 engine and session factory setup."""

from __future__ import annotations

from functools import lru_cache

from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import get_settings
from app.core.exceptions import DatabaseError


@lru_cache(maxsize=4)
def get_engine(database_url: str | None = None) -> Engine:
    """Create and cache a SQLAlchemy 2.0 Engine for the configured database URL."""
    url = (database_url if database_url is not None else get_settings().database_url).strip()
    if not url:
        raise DatabaseError("Database connection URL is not configured.")

    connect_args = {"connect_timeout": 5} if url.startswith("postgresql") else {}
    return create_engine(
        url,
        pool_pre_ping=True,
        connect_args=connect_args,
    )


@lru_cache(maxsize=4)
def get_session_factory(database_url: str | None = None) -> sessionmaker[Session]:
    """Return a cached sessionmaker bound to the configured SQLAlchemy Engine."""
    engine = get_engine(database_url=database_url)
    return sessionmaker(
        bind=engine,
        autoflush=False,
        autocommit=False,
        expire_on_commit=False,
        class_=Session,
    )


def reset_db_cache() -> None:
    """Dispose cached engines and clear engine/sessionmaker caches (for tests)."""
    get_session_factory.cache_clear()
    get_engine.cache_clear()
