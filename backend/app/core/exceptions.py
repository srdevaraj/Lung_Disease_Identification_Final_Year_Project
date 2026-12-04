"""Custom exception hierarchy for model loading, preprocessing, and inference."""


class ModelLoadError(Exception):
    """Raised when AI model configuration, thresholds, or weights fail to load."""


class ImagePreprocessingError(Exception):
    """Raised when an input image cannot be decoded or preprocessed."""


class PredictionError(Exception):
    """Raised when model inference fails."""


class GradCAMError(Exception):
    """Raised when Grad-CAM explanation generation fails or receives invalid inputs."""
