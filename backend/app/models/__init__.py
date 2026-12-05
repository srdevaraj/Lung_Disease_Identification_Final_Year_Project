"""ORM model exports for Alembic metadata discovery and repository usage."""

from app.models.generated_report import GeneratedReport
from app.models.prediction import Prediction
from app.models.user import User
from app.models.xray_analysis import XrayAnalysis

__all__ = ["User", "XrayAnalysis", "Prediction", "GeneratedReport"]
