"""SQLAlchemy 2.0 ORM model for persisted chest X-ray analyses."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import TYPE_CHECKING, Optional

from sqlalchemy import JSON, Boolean, DateTime, Float, ForeignKey, Integer, String, Text, Uuid, func
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base

if TYPE_CHECKING:
    from app.models.generated_report import GeneratedReport
    from app.models.prediction import Prediction
    from app.models.user import User


class XrayAnalysis(Base):
    """Persisted chest X-ray analysis metadata, classification summary, and Grad-CAM metadata."""

    __tablename__ = "xray_analyses"

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    user_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("users.id", ondelete="SET NULL"),
        index=True,
        nullable=True,
    )
    original_filename: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    image_format: Mapped[str] = mapped_column(String(16), nullable=False)
    image_width: Mapped[int] = mapped_column(Integer, nullable=False)
    image_height: Mapped[int] = mapped_column(Integer, nullable=False)
    image_size_bytes: Mapped[int] = mapped_column(Integer, nullable=False)

    analysis_status: Mapped[str] = mapped_column(
        String(32), nullable=False, default="completed"
    )
    model_name: Mapped[str] = mapped_column(String(255), nullable=False)
    ensemble_type: Mapped[str] = mapped_column(String(64), nullable=False)
    architectures: Mapped[list[str]] = mapped_column(JSON, nullable=False)
    device: Mapped[str] = mapped_column(String(32), nullable=False)
    inference_time_ms: Mapped[float] = mapped_column(Float, nullable=False)
    any_threshold_crossed: Mapped[bool] = mapped_column(Boolean, nullable=False)
    positive_findings: Mapped[list[str]] = mapped_column(JSON, nullable=False)
    summary_message: Mapped[str] = mapped_column(Text, nullable=False)

    gradcam_requested: Mapped[bool] = mapped_column(Boolean, nullable=False)
    gradcam_generated: Mapped[bool] = mapped_column(Boolean, nullable=False)
    gradcam_disease: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    gradcam_granularity: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    gradcam_architectures: Mapped[list[str]] = mapped_column(
        JSON, nullable=False, default=list
    )
    gradcam_target_layers: Mapped[dict[str, str]] = mapped_column(
        JSON, nullable=False, default=dict
    )
    gradcam_colormap: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    gradcam_processing_time_ms: Mapped[Optional[float]] = mapped_column(
        Float, nullable=True
    )
    gradcam_reason: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    user: Mapped[Optional["User"]] = relationship(back_populates="analyses")
    predictions: Mapped[list["Prediction"]] = relationship(
        back_populates="analysis",
        cascade="all, delete-orphan",
        order_by="Prediction.id",
    )
    reports: Mapped[list["GeneratedReport"]] = relationship(
        back_populates="analysis",
        cascade="all, delete-orphan",
        order_by="GeneratedReport.created_at.desc()",
    )
