"""FastAPI application entrypoint, lifecycle management, and exception handlers."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.v1.api import api_router
from app.core.config import get_settings
from app.core.exceptions import (
    AnalysisNotFoundError,
    AuthenticationError,
    DatabaseError,
    DuplicateEmailError,
    FileValidationError,
    GradCAMError,
    ImagePreprocessingError,
    ModelLoadError,
    PredictionError,
    ReportGenerationError,
    ReportNotFoundError,
)
from app.core.logging import configure_logging, get_logger
from app.middleware.request_logging import RequestLoggingMiddleware
from app.schemas.health import RootInfoResponse
from app.services.ai.local_llm_service import LocalLLMReportService
from app.services.ai.model_loader import CuraModelLoader
from app.services.health_service import HealthService

logger = get_logger("app.main")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage application startup and shutdown without eagerly loading AI weights."""
    active_settings = get_settings()
    configure_logging(active_settings.log_level)

    logger.info(
        "Starting %s (version=%s, env=%s, device=%s, model_loading=lazy)",
        active_settings.app_name,
        active_settings.app_version,
        active_settings.app_env,
        active_settings.device,
    )
    try:
        yield
    finally:
        logger.info("Shutting down %s", active_settings.app_name)
        CuraModelLoader.clear_cache()
        LocalLLMReportService.unload_model()


def _register_exception_handlers(application: FastAPI) -> None:
    """Register centralized exception handlers that never expose paths or tracebacks."""

    @application.exception_handler(FileValidationError)
    async def handle_file_validation_error(
        request: Request, exc: FileValidationError
    ) -> JSONResponse:
        logger.warning("Upload validation failed (%d): %s", exc.status_code, exc.message)
        return JSONResponse(status_code=exc.status_code, content={"detail": exc.message})

    @application.exception_handler(ImagePreprocessingError)
    async def handle_image_preprocessing_error(
        request: Request, exc: ImagePreprocessingError
    ) -> JSONResponse:
        logger.warning("Image preprocessing failed: %s", type(exc).__name__)
        return JSONResponse(
            status_code=400,
            content={"detail": "Invalid or unreadable chest X-ray image."},
        )

    @application.exception_handler(GradCAMError)
    async def handle_gradcam_error(request: Request, exc: GradCAMError) -> JSONResponse:
        msg = str(exc)
        if msg.startswith(("Unsupported", "Disease name must be")):
            logger.warning("Grad-CAM request validation error: %s", msg)
            return JSONResponse(status_code=400, content={"detail": msg})
        logger.error("Grad-CAM runtime failure: %s", type(exc).__name__)
        return JSONResponse(
            status_code=500,
            content={"detail": "Failed to generate Grad-CAM attention explanation."},
        )

    @application.exception_handler(ModelLoadError)
    async def handle_model_load_error(request: Request, exc: ModelLoadError) -> JSONResponse:
        logger.error("Model load failure: %s", type(exc).__name__)
        return JSONResponse(
            status_code=503,
            content={"detail": "AI analysis models are currently unavailable."},
        )

    @application.exception_handler(PredictionError)
    async def handle_prediction_error(request: Request, exc: PredictionError) -> JSONResponse:
        logger.error("Prediction failure: %s", type(exc).__name__)
        return JSONResponse(
            status_code=500,
            content={"detail": "Failed to complete chest X-ray classification."},
        )

    @application.exception_handler(AuthenticationError)
    async def handle_authentication_error(
        request: Request, exc: AuthenticationError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=401,
            content={"detail": str(exc)},
            headers={"WWW-Authenticate": "Bearer"},
        )

    @application.exception_handler(DuplicateEmailError)
    async def handle_duplicate_email_error(
        request: Request, exc: DuplicateEmailError
    ) -> JSONResponse:
        return JSONResponse(status_code=409, content={"detail": str(exc)})

    @application.exception_handler(AnalysisNotFoundError)
    async def handle_analysis_not_found_error(
        request: Request, exc: AnalysisNotFoundError
    ) -> JSONResponse:
        return JSONResponse(status_code=404, content={"detail": str(exc)})

    @application.exception_handler(ReportNotFoundError)
    async def handle_report_not_found_error(
        request: Request, exc: ReportNotFoundError
    ) -> JSONResponse:
        return JSONResponse(status_code=404, content={"detail": str(exc)})

    @application.exception_handler(ReportGenerationError)
    async def handle_report_generation_error(
        request: Request, exc: ReportGenerationError
    ) -> JSONResponse:
        logger.error("Report generation failure: %s", type(exc).__name__)
        return JSONResponse(
            status_code=500,
            content={"detail": "Failed to generate radiology draft report."},
        )

    @application.exception_handler(DatabaseError)
    async def handle_database_error(request: Request, exc: DatabaseError) -> JSONResponse:
        logger.error("Database failure on %s: %s", request.url.path, type(exc).__name__)
        return JSONResponse(
            status_code=503,
            content={"detail": "Database service is temporarily unavailable."},
        )

    @application.exception_handler(Exception)
    async def handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        logger.error("Unhandled exception on %s: %s", request.url.path, type(exc).__name__)
        return JSONResponse(
            status_code=500,
            content={"detail": "An unexpected internal server error occurred."},
        )


def create_app() -> FastAPI:
    """Construct and configure the FastAPI application instance."""
    active_settings = get_settings()
    configure_logging(active_settings.log_level)

    application = FastAPI(
        title=active_settings.app_name,
        version=active_settings.app_version,
        description=(
            "Multimodal Generative AI Framework for Chest X-ray Disease Classification, "
            "Abnormality Localization and Intelligent Radiology Report Generation."
        ),
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=list(active_settings.cors_origins),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    application.add_middleware(RequestLoggingMiddleware)

    _register_exception_handlers(application)
    application.include_router(api_router, prefix=active_settings.api_v1_prefix)

    @application.get(
        "/",
        response_model=RootInfoResponse,
        tags=["Root"],
        summary="Application Information",
    )
    def read_root() -> RootInfoResponse:
        """Return basic application metadata and API documentation links."""
        return HealthService(active_settings).get_root_info()

    return application


app = create_app()
