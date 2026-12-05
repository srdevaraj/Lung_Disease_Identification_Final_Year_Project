"""SQLAlchemy 2.0 ORM model for AI-assisted preliminary radiology draft reports."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import TYPE_CHECKING, Optional

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    Uuid,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base

if TYPE_CHECKING:
    from app.models.user import User
    from app.models.xray_analysis import XrayAnalysis


class GeneratedReport(Base):
    """Persisted non-diagnostic preliminary radiology draft linked to an XrayAnalysis."""

    __tablename__ = "generated_reports"

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    analysis_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("xray_analyses.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    user_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("users.id", ondelete="SET NULL"),
        index=True,
        nullable=True,
    )

    report_title: Mapped[str] = mapped_column(String(255), nullable=False)
    report_status: Mapped[str] = mapped_column(
        String(32), nullable=False, default="generated"
    )
    generation_mode: Mapped[str] = mapped_column(String(32), nullable=False)
    model_name: Mapped[str] = mapped_column(String(255), nullable=False)

    clinical_context_summary: Mapped[str] = mapped_column(Text, nullable=False)
    findings_section: Mapped[str] = mapped_column(Text, nullable=False)
    impression_section: Mapped[str] = mapped_column(Text, nullable=False)
    positive_findings: Mapped[list[str]] = mapped_column(JSON, nullable=False)
    predictions_snapshot: Mapped[list[dict]] = mapped_column(JSON, nullable=False)
    gradcam_summary: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    limitations_section: Mapped[str] = mapped_column(Text, nullable=False)
    disclaimer: Mapped[str] = mapped_column(Text, nullable=False)
    full_report_text: Mapped[str] = mapped_column(Text, nullable=False)

    validation_passed: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=True
    )
    validation_notes: Mapped[list[str]] = mapped_column(
        JSON, nullable=False, default=list
    )
    generation_time_ms: Mapped[float] = mapped_column(Float, nullable=False)
    prompt_tokens: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    completion_tokens: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    analysis: Mapped["XrayAnalysis"] = relationship(back_populates="reports")
    user: Mapped[Optional["User"]] = relationship(back_populates="reports")
