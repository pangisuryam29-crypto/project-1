"""Persisted URL scanning API."""

from fastapi import APIRouter, Depends, HTTPException

from backend.app.api.dependencies import get_scan_repository
from backend.app.database.repository import ScanRepository
from backend.app.schemas.prediction import ScanResponse, URLScanRequest
from backend.app.services.prediction_service import scan_url
from ml.url_validator import URLValidationError

router = APIRouter()


@router.post(
    "/scan",
    response_model=ScanResponse,
    tags=["scan-history"],
    summary="Scan a URL and persist the actual model result",
)
def create_scan(
    request: URLScanRequest,
    repository: ScanRepository = Depends(get_scan_repository),
) -> ScanResponse:
    try:
        result = scan_url(request.url)
    except URLValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=503,
            detail="The trained classical prediction model is unavailable.",
        ) from exc
    return ScanResponse(**repository.create_scan(result).as_response())
