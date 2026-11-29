"""Model comparison API."""

from fastapi import APIRouter, HTTPException

from backend.app.schemas.prediction import ModelComparisonResponse
from backend.app.services.model_comparison_service import load_model_comparison

router = APIRouter()


@router.get(
    "/models/comparison",
    response_model=ModelComparisonResponse,
    tags=["models"],
    summary="Return saved classical and quantum evaluation results",
)
def model_comparison() -> ModelComparisonResponse:
    try:
        result = load_model_comparison()
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=503,
            detail="Classical model comparison is unavailable; train the models first.",
        ) from exc
    return ModelComparisonResponse(**result)
