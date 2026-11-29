"""Analytics dashboard API."""

from fastapi import APIRouter, Depends

from backend.app.api.dependencies import get_scan_repository
from backend.app.database.repository import ScanRepository
from backend.app.schemas.prediction import DashboardStatsResponse

router = APIRouter()


@router.get(
    "/dashboard/stats",
    response_model=DashboardStatsResponse,
    tags=["analytics"],
    summary="Get counts computed from persisted scans",
)
def dashboard_stats(
    repository: ScanRepository = Depends(get_scan_repository),
) -> DashboardStatsResponse:
    return DashboardStatsResponse(**repository.dashboard_stats())
