from fastapi import APIRouter

from app.core.config import get_settings
from app.schemas.system import HealthResponse, SystemInfoResponse

router = APIRouter()


@router.get("/health", response_model=HealthResponse, tags=["system"])
def health() -> HealthResponse:
    return HealthResponse(status="ok")


@router.get("/system/info", response_model=SystemInfoResponse, tags=["system"])
def system_info() -> SystemInfoResponse:
    settings = get_settings()
    return SystemInfoResponse(name=settings.app_name, version=settings.app_version)
