"""CSV and PDF reporting API."""

import csv
import io
import logging
from collections.abc import Iterator

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import Response, StreamingResponse

from backend.app.api.dependencies import get_scan_repository
from backend.app.database.repository import ScanRepository
from backend.app.services.model_comparison_service import load_model_comparison
from backend.app.services.report_service import (
    build_scan_report_pdf,
    redact_url_for_report,
)

router = APIRouter()
logger = logging.getLogger(__name__)
CSV_COLUMNS = (
    "scan_id",
    "scan_timestamp",
    "submitted_url",
    "classification",
    "risk_category",
    "risk_score",
    "model_disagreement",
)


def _csv_stream(rows: list[tuple[object, ...]]) -> Iterator[str]:
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(CSV_COLUMNS)
    yield buffer.getvalue()
    buffer.seek(0)
    buffer.truncate(0)
    for row in rows:
        writer.writerow(row)
        yield buffer.getvalue()
        buffer.seek(0)
        buffer.truncate(0)


@router.get(
    "/reports/csv",
    tags=["reports"],
    summary="Download persisted scan history as CSV",
    response_class=StreamingResponse,
    responses={
        200: {
            "description": "CSV report for persisted scans.",
            "content": {
                "text/csv": {
                    "schema": {"type": "string"},
                }
            },
        },
        503: {"description": "The scan-history database is unavailable."},
    },
)
def export_scan_history(
    repository: ScanRepository = Depends(get_scan_repository),
) -> StreamingResponse:
    return StreamingResponse(
        _csv_stream(
            [
                (
                    *row[:2],
                    redact_url_for_report(str(row[2])),
                    *row[3:],
                )
                for row in repository.list_csv_rows()
            ]
        ),
        media_type="text/csv; charset=utf-8",
        headers={
            "Content-Disposition": 'attachment; filename="scan-history.csv"',
            "Cache-Control": "private, no-store",
        },
    )


@router.get(
    "/reports/pdf",
    tags=["reports"],
    summary="Download a PDF report for persisted scans",
    response_class=Response,
    responses={
        200: {
            "description": "PDF report for persisted scans.",
            "content": {
                "application/pdf": {
                    "schema": {"type": "string", "format": "binary"},
                }
            },
        },
        404: {"description": "No saved scans are available to report."},
        503: {"description": "The scan-history database is unavailable."},
    },
)
def export_scan_report_pdf(
    repository: ScanRepository = Depends(get_scan_repository),
) -> Response:
    scans = repository.list_report_scans()
    if not scans:
        raise HTTPException(
            status_code=404,
            detail="No saved scans are available for a report.",
        )

    try:
        evaluation = load_model_comparison()
    except FileNotFoundError:
        logger.warning(
            "PDF report generated without model evaluation data because "
            "saved comparison files are unavailable."
        )
        evaluation = None

    return Response(
        content=build_scan_report_pdf(scans, evaluation),
        media_type="application/pdf",
        headers={
            "Content-Disposition": 'attachment; filename="scan-history-report.pdf"',
            "Cache-Control": "private, no-store",
        },
    )
