"""Repository layer for persisting and retrieving generated radiology draft reports."""

from __future__ import annotations

import uuid

from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.core.exceptions import DatabaseError
from app.core.logging import get_logger
from app.models.generated_report import GeneratedReport

logger = get_logger("app.repositories.report")


class ReportRepository:
    """Encapsulates SQLAlchemy 2.0 persistence operations for GeneratedReport records."""

    def __init__(self, db: Session) -> None:
        self._db = db

    def create_report(self, report: GeneratedReport) -> GeneratedReport:
        """Persist a new GeneratedReport record."""
        try:
            self._db.add(report)
            self._db.commit()
            self._db.refresh(report)
            return report
        except SQLAlchemyError as exc:
            self._db.rollback()
            logger.error("Failed to persist generated report: %s", type(exc).__name__)
            raise DatabaseError("Failed to persist generated radiology draft report.") from exc

    def get_report_by_id(
        self,
        report_id: uuid.UUID,
        user_id: uuid.UUID | None = None,
    ) -> GeneratedReport | None:
        """Fetch a single GeneratedReport by ID, optionally scoped to `user_id`."""
        try:
            stmt = select(GeneratedReport).where(GeneratedReport.id == report_id)
            if user_id is not None:
                stmt = stmt.where(GeneratedReport.user_id == user_id)
            return self._db.execute(stmt).scalar_one_or_none()
        except SQLAlchemyError as exc:
            logger.error("Failed to retrieve generated report: %s", type(exc).__name__)
            raise DatabaseError("Failed to retrieve generated radiology draft report.") from exc

    def get_latest_for_analysis(
        self,
        analysis_id: uuid.UUID,
        user_id: uuid.UUID | None = None,
    ) -> GeneratedReport | None:
        """Fetch the most recent GeneratedReport for an analysis, optionally scoped to `user_id`."""
        try:
            stmt = (
                select(GeneratedReport)
                .where(GeneratedReport.analysis_id == analysis_id)
                .order_by(GeneratedReport.created_at.desc(), GeneratedReport.id.desc())
                .limit(1)
            )
            if user_id is not None:
                stmt = stmt.where(GeneratedReport.user_id == user_id)
            return self._db.execute(stmt).scalar_one_or_none()
        except SQLAlchemyError as exc:
            logger.error("Failed to retrieve latest analysis report: %s", type(exc).__name__)
            raise DatabaseError("Failed to retrieve radiology draft report for analysis.") from exc

    def list_for_analysis(
        self,
        analysis_id: uuid.UUID,
        user_id: uuid.UUID | None = None,
    ) -> list[GeneratedReport]:
        """List all GeneratedReport records for an analysis sorted newest-first."""
        try:
            stmt = (
                select(GeneratedReport)
                .where(GeneratedReport.analysis_id == analysis_id)
                .order_by(GeneratedReport.created_at.desc(), GeneratedReport.id.desc())
            )
            if user_id is not None:
                stmt = stmt.where(GeneratedReport.user_id == user_id)
            return list(self._db.execute(stmt).scalars().all())
        except SQLAlchemyError as exc:
            logger.error("Failed to list analysis reports: %s", type(exc).__name__)
            raise DatabaseError("Failed to list radiology draft reports.") from exc
