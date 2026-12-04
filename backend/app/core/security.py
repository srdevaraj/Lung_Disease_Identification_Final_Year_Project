"""Authentication, Argon2 password hashing, PyJWT tokens, and HTTPBearer dependencies."""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Any, Optional

import jwt
from fastapi import Depends, Security
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pwdlib import PasswordHash
from pwdlib.hashers.argon2 import Argon2Hasher
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.core.exceptions import AuthenticationError
from app.db.session import get_db

if TYPE_CHECKING:
    from app.models.user import User

password_hasher = PasswordHash((Argon2Hasher(),))
bearer_scheme = HTTPBearer(auto_error=False, scheme_name="BearerAuth")


def normalize_email(email: str) -> str:
    """Normalize email addresses consistently for storage and lookup."""
    return email.strip().lower()


def hash_password(password: str) -> str:
    """Hash a plaintext password using Argon2."""
    return password_hasher.hash(password)


def verify_password(plain_password: str, hashed_password: str) -> bool:
    """Verify a plaintext password against a stored Argon2 hash."""
    if not plain_password or not hashed_password:
        return False
    try:
        return bool(password_hasher.verify(plain_password, hashed_password))
    except Exception:
        return False


def create_access_token(
    subject: str | uuid.UUID,
    settings: Settings | None = None,
    expires_delta: timedelta | None = None,
) -> tuple[str, int, datetime]:
    """Create a signed JWT access token containing sub, iat, and exp claims."""
    active_settings = settings or get_settings()
    if not active_settings.jwt_secret_key:
        raise AuthenticationError("Authentication token signing is not configured.")

    now = datetime.now(timezone.utc)
    delta = expires_delta or timedelta(minutes=active_settings.access_token_expire_minutes)
    expires_at = now + delta
    expires_in = max(0, int(delta.total_seconds()))

    payload = {
        "sub": str(subject),
        "iat": int(now.timestamp()),
        "exp": int(expires_at.timestamp()),
    }
    token = jwt.encode(
        payload,
        active_settings.jwt_secret_key,
        algorithm=active_settings.jwt_algorithm,
    )
    return token, expires_in, expires_at


def decode_access_token(
    token: str,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Decode and validate a JWT access token's signature, expiration, and claims."""
    active_settings = settings or get_settings()
    if not active_settings.jwt_secret_key:
        raise AuthenticationError("Authentication token verification is not configured.")

    try:
        payload = jwt.decode(
            token,
            active_settings.jwt_secret_key,
            algorithms=[active_settings.jwt_algorithm],
            options={"require": ["sub", "iat", "exp"]},
        )
    except (jwt.ExpiredSignatureError, jwt.InvalidTokenError, TypeError, ValueError) as exc:
        raise AuthenticationError("Invalid or expired authentication token.") from exc

    sub = payload.get("sub")
    if not isinstance(sub, str) or not sub.strip():
        raise AuthenticationError("Invalid authentication token subject.")

    return payload


def get_current_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Security(bearer_scheme),
    db: Session = Depends(get_db),
) -> "User":
    """FastAPI dependency returning the authenticated active User from HTTPBearer JWT."""
    if (
        credentials is None
        or credentials.scheme.lower() != "bearer"
        or not credentials.credentials.strip()
    ):
        raise AuthenticationError("Authentication credentials were not provided.")

    payload = decode_access_token(credentials.credentials)

    try:
        user_id = uuid.UUID(payload["sub"])
    except (ValueError, KeyError, TypeError) as exc:
        raise AuthenticationError("Invalid authentication token subject.") from exc

    from app.repositories.user_repository import UserRepository

    user = UserRepository(db).get_by_id(user_id)
    if user is None or not user.is_active:
        raise AuthenticationError("Invalid or inactive authentication credentials.")

    return user
