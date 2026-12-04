"""FastAPI database session dependency provider."""

from __future__ import annotations

from collections.abc import Generator

from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.core.exceptions import DatabaseError
from app.db.database import get_session_factory


def get_db() -> Generator[Session, None, None]:
    """Yield a SQLAlchemy 2.0 session and ensure rollback/cleanup on errors."""
    try:
        session_factory = get_session_factory()
        db = session_factory()
    except DatabaseError:
        raise
    except SQLAlchemyError as exc:
        raise DatabaseError("Database service is currently unavailable.") from exc

    try:
        yield db
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()
