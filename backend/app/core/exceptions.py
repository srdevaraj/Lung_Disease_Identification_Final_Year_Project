"""Custom exception hierarchy for model loading, validation, preprocessing, and inference."""


class ModelLoadError(Exception):
    """Raised when AI model configuration, thresholds, or weights fail to load."""


class ImagePreprocessingError(Exception):
    """Raised when an input image cannot be decoded or preprocessed."""


class PredictionError(Exception):
    """Raised when model inference fails."""


class GradCAMError(Exception):
    """Raised when Grad-CAM explanation generation fails or receives invalid inputs."""


class FileValidationError(Exception):
    """Raised when an uploaded file fails size, format, or content validation."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


class DatabaseError(Exception):
    """Raised when database connectivity or persistence fails."""


class AnalysisNotFoundError(Exception):
    """Raised when a requested X-ray analysis record does not exist."""


class AuthenticationError(Exception):
    """Raised when credentials or JWT bearer authentication fail."""


class DuplicateEmailError(Exception):
    """Raised when attempting to register an already registered email address."""


class ReportNotFoundError(Exception):
    """Raised when a requested generated radiology report does not exist."""


class ReportGenerationError(Exception):
    """Raised when local report generation encounters an unrecoverable error."""
