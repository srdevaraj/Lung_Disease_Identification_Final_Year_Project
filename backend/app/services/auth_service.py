"""Authentication service handling registration, login, and token issuance."""

from __future__ import annotations

from app.core.config import Settings, get_settings
from app.core.exceptions import AuthenticationError, DuplicateEmailError
from app.core.security import (
    create_access_token,
    hash_password,
    normalize_email,
    verify_password,
)
from app.repositories.user_repository import UserRepository
from app.schemas.auth import LoginRequest, RegisterRequest, TokenResponse
from app.schemas.user import UserResponse


class AuthService:
    """Coordinates user registration, credential verification, and JWT issuance."""

    def __init__(
        self,
        user_repository: UserRepository,
        settings: Settings | None = None,
    ) -> None:
        self._user_repository = user_repository
        self._settings = settings or get_settings()

    def register(self, payload: RegisterRequest) -> UserResponse:
        """Register a new user account with normalized email and Argon2 password hash."""
        normalized_email = normalize_email(str(payload.email))
        existing = self._user_repository.get_by_email(normalized_email)
        if existing is not None:
            raise DuplicateEmailError("An account with this email already exists.")

        hashed = hash_password(payload.password)
        created = self._user_repository.create_user(
            full_name=payload.full_name,
            email=normalized_email,
            hashed_password=hashed,
        )
        return UserResponse.model_validate(created)

    def login(self, payload: LoginRequest) -> TokenResponse:
        """Authenticate user credentials and return a signed JWT access token."""
        normalized_email = normalize_email(str(payload.email))
        user = self._user_repository.get_by_email(normalized_email)

        if user is None or not verify_password(payload.password, user.hashed_password):
            raise AuthenticationError("Invalid email or password.")

        if not user.is_active:
            raise AuthenticationError("User account is inactive.")

        token, expires_in, expires_at = create_access_token(
            subject=user.id,
            settings=self._settings,
        )
        return TokenResponse(
            access_token=token,
            token_type="bearer",
            expires_in=expires_in,
            expires_at=expires_at,
        )
