"""Scan history API."""

from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query

from backend.app.api.dependencies import get_scan_repository
from backend.app.database.repository import ScanRepository
from backend.app.schemas.prediction import ScanHistoryResponse, ScanResponse

router = APIRouter()


@router.get(
    "/history",
    response_model=ScanHistoryResponse,
    tags=["scan-history"],
    summary="List saved scans newest first",
    responses={
        503: {"description": "The scan-history database is unavailable."},
    },
)
def list_history(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    search: str | None = Query(default=None, max_length=200),
    classification: Literal["phishing", "legitimate", "uncertain"] | None = Query(
        default=None
    ),
    risk_category: Literal["low", "moderate", "high"] | None = Query(default=None),
    repository: ScanRepository = Depends(get_scan_repository),
) -> ScanHistoryResponse:
    records, total = repository.list_scans(
        limit=limit,
        offset=offset,
        search=search.strip() if search and search.strip() else None,
        classification=classification,
        risk_category=risk_category,
    )
    return ScanHistoryResponse(
        items=[ScanResponse(**record.as_response()) for record in records],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get(
    "/history/{scan_id}",
    response_model=ScanResponse,
    tags=["scan-history"],
    summary="Get one saved scan by ID",
)
def get_history_item(
    scan_id: int,
    repository: ScanRepository = Depends(get_scan_repository),
) -> ScanResponse:
    record = repository.get_scan(scan_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Scan was not found.")
    return ScanResponse(**record.as_response())
