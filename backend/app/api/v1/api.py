"""API v1 router registration."""

from __future__ import annotations

from fastapi import APIRouter

from app.api.v1.endpoints import auth, health, reports, xray

api_router = APIRouter()
api_router.include_router(health.router, tags=["Health"])
api_router.include_router(auth.router, prefix="/auth", tags=["Authentication"])
api_router.include_router(xray.router, prefix="/xray", tags=["X-Ray Analysis"])
api_router.include_router(reports.router, prefix="/reports", tags=["Reports"])
