"""SQLAlchemy 2.0 ORM model for per-disease predictions linked to an X-ray analysis."""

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
    UniqueConstraint,
    Uuid,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base

if TYPE_CHECKING:
    from app.models.xray_analysis import XrayAnalysis


class Prediction(Base):
    """Persisted multi-label disease probability and threshold status for an analysis."""

    __tablename__ = "predictions"
    __table_args__ = (
        UniqueConstraint(
            "analysis_id",
            "disease_name",
            name="uq_predictions_analysis_disease",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    analysis_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("xray_analyses.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    disease_name: Mapped[str] = mapped_column(String(64), nullable=False)
    prediction_score: Mapped[float] = mapped_column(Float, nullable=False)
    threshold: Mapped[float] = mapped_column(Float, nullable=False)
    predicted: Mapped[bool] = mapped_column(Boolean, nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False)
    model_scores: Mapped[Optional[dict[str, float]]] = mapped_column(
        JSON, nullable=True, default=None
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    analysis: Mapped["XrayAnalysis"] = relationship(back_populates="predictions")
