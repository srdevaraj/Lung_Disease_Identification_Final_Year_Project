"""Repository layer for persisting and retrieving chest X-ray analyses."""

from __future__ import annotations

import uuid
from collections.abc import Sequence

from sqlalchemy import select, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, selectinload

from app.core.exceptions import DatabaseError
from app.core.logging import get_logger
from app.models.prediction import Prediction
from app.models.xray_analysis import XrayAnalysis

logger = get_logger("app.repositories.xray")


class XrayRepository:
    """Encapsulates SQLAlchemy 2.0 persistence operations for X-ray analyses."""

    def __init__(self, db: Session) -> None:
        self._db = db

    def ping(self) -> bool:
        """Verify active database connectivity with a lightweight query."""
        try:
            self._db.execute(text("SELECT 1"))
            return True
        except SQLAlchemyError as exc:
            logger.error("Database connectivity check failed: %s", type(exc).__name__)
            raise DatabaseError("Database service is unavailable.") from exc

    def create_analysis(
        self,
        analysis: XrayAnalysis,
        predictions: Sequence[Prediction],
    ) -> XrayAnalysis:
        """Persist an XrayAnalysis record and its 14 Prediction rows atomically."""
        try:
            analysis.predictions = list(predictions)
            self._db.add(analysis)
            self._db.commit()
            self._db.refresh(analysis)
            return analysis
        except SQLAlchemyError as exc:
            self._db.rollback()
            logger.error("Failed to persist X-ray analysis: %s", type(exc).__name__)
            raise DatabaseError("Failed to persist chest X-ray analysis record.") from exc

    def get_analysis_by_id(self, analysis_id: uuid.UUID) -> XrayAnalysis | None:
        """Retrieve a persisted XrayAnalysis with its ordered Prediction rows."""
        try:
            stmt = (
                select(XrayAnalysis)
                .options(selectinload(XrayAnalysis.predictions))
                .where(XrayAnalysis.id == analysis_id)
            )
            return self._db.execute(stmt).scalar_one_or_none()
        except SQLAlchemyError as exc:
            logger.error("Failed to retrieve X-ray analysis: %s", type(exc).__name__)
            raise DatabaseError("Failed to retrieve chest X-ray analysis record.") from exc

    def list_analyses(self, limit: int = 20, offset: int = 0) -> list[XrayAnalysis]:
        """List recent X-ray analyses ordered newest-first."""
        try:
            stmt = (
                select(XrayAnalysis)
                .options(selectinload(XrayAnalysis.predictions))
                .order_by(XrayAnalysis.created_at.desc())
                .limit(limit)
                .offset(offset)
            )
            return list(self._db.execute(stmt).scalars().all())
        except SQLAlchemyError as exc:
            logger.error("Failed to list X-ray analyses: %s", type(exc).__name__)
            raise DatabaseError("Failed to retrieve chest X-ray analysis records.") from exc
