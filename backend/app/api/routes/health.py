import sqlite3
import logging

from fastapi import APIRouter, Depends, HTTPException

from backend.app.api.dependencies import get_scan_repository
from backend.app.database.repository import ScanRepository

router = APIRouter()
logger = logging.getLogger(__name__)


@router.get("/health", tags=["health"], summary="Check API health")
def health_check(
    repository: ScanRepository = Depends(get_scan_repository),
) -> dict[str, str]:
    try:
        repository.check_connection()
    except sqlite3.Error as exc:
        logger.exception("Scan-history database health check failed.")
        raise HTTPException(
            status_code=503,
            detail="The scan-history database is unavailable.",
        ) from exc
    return {"status": "healthy"}
