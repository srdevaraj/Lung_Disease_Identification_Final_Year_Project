"""FastAPI application entrypoint and lifecycle management."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.v1.api import api_router
from app.core.config import get_settings
from app.core.logging import configure_logging, get_logger
from app.middleware.request_logging import RequestLoggingMiddleware
from app.schemas.health import RootInfoResponse
from app.services.ai.model_loader import CuraModelLoader
from app.services.health_service import HealthService


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage application startup and shutdown without eagerly loading AI weights."""
    active_settings = get_settings()
    configure_logging(active_settings.log_level)
    logger = get_logger("app.main")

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
