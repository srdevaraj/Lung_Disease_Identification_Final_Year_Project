"""Repository layer for User persistence and lookup queries."""

from __future__ import annotations

import uuid

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session

from app.core.exceptions import DatabaseError, DuplicateEmailError
from app.core.logging import get_logger
from app.core.security import normalize_email
from app.models.user import User

logger = get_logger("app.repositories.user")


class UserRepository:
    """Encapsulates parameterized SQLAlchemy 2.0 queries for User accounts."""

    def __init__(self, db: Session) -> None:
        self._db = db

    def get_by_id(self, user_id: uuid.UUID) -> User | None:
        """Retrieve a user by primary UUID."""
        try:
            stmt = select(User).where(User.id == user_id)
            return self._db.execute(stmt).scalar_one_or_none()
        except SQLAlchemyError as exc:
            logger.error("Failed to fetch user by ID: %s", type(exc).__name__)
            raise DatabaseError("Failed to retrieve user record.") from exc

    def get_by_email(self, email: str) -> User | None:
        """Retrieve a user by normalized email address."""
        normalized = normalize_email(email)
        try:
            stmt = select(User).where(User.email == normalized)
            return self._db.execute(stmt).scalar_one_or_none()
        except SQLAlchemyError as exc:
            logger.error("Failed to fetch user by email: %s", type(exc).__name__)
            raise DatabaseError("Failed to retrieve user record.") from exc

    def create_user(
        self,
        full_name: str,
        email: str,
        hashed_password: str,
        is_active: bool = True,
    ) -> User:
        """Persist a new User record with a normalized unique email."""
        normalized = normalize_email(email)
        user = User(
            full_name=full_name,
            email=normalized,
            hashed_password=hashed_password,
            is_active=is_active,
        )
        try:
            self._db.add(user)
            self._db.commit()
            self._db.refresh(user)
            return user
        except IntegrityError as exc:
            self._db.rollback()
            logger.warning("Duplicate email registration attempt rejected.")
            raise DuplicateEmailError("An account with this email already exists.") from exc
        except SQLAlchemyError as exc:
            self._db.rollback()
            logger.error("Failed to persist new user: %s", type(exc).__name__)
            raise DatabaseError("Failed to create user account.") from exc
