"""Prediction API for local-only phishing URL analysis."""

from fastapi import APIRouter, HTTPException

from backend.app.schemas.prediction import URLPredictionResponse, URLScanRequest
from backend.app.services.prediction_service import scan_url
from ml.url_validator import URLValidationError

router = APIRouter()


@router.post(
    "/predict",
    response_model=URLPredictionResponse,
    tags=["prediction"],
    summary="Classify a URL locally and explain model/risk evidence",
)
def predict(request: URLScanRequest) -> URLPredictionResponse:
    try:
        result = scan_url(request.url)
    except URLValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=503,
            detail="The trained classical prediction model is unavailable.",
        ) from exc
    return URLPredictionResponse(**result)
