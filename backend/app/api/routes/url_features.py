from typing import Annotated

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from ml.url_features import (
    FEATURE_NAMES,
    FEATURE_SCHEMA_VERSION,
    extract_url_features,
)
from ml.url_validator import MAX_URL_LENGTH, URLValidationError

router = APIRouter()


class URLFeatureRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    url: Annotated[str, Field(strict=True, min_length=1, max_length=MAX_URL_LENGTH)]


class URLFeatureResponse(BaseModel):
    feature_schema_version: str
    feature_names: list[str]
    features: dict[str, int]


@router.post(
    "/url-features",
    response_model=URLFeatureResponse,
    tags=["url-features"],
    summary="Extract URL-only features without visiting the URL",
)
async def extract_features(request: URLFeatureRequest) -> URLFeatureResponse:
    try:
        features = extract_url_features(request.url)
    except URLValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    if tuple(features) != FEATURE_NAMES:
        raise RuntimeError("URL feature output does not match the model schema.")
    return URLFeatureResponse(
        feature_schema_version=FEATURE_SCHEMA_VERSION,
        feature_names=list(FEATURE_NAMES),
        features=features,
    )
