"""Pydantic schemas for prediction and scan API responses."""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from ml.url_validator import MAX_URL_LENGTH


class URLScanRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    url: str = Field(strict=True, min_length=1, max_length=MAX_URL_LENGTH)


class ModelPrediction(BaseModel):
    available: bool
    classification: Literal["phishing", "legitimate"] | None
    model_version: str | None
    confidence: float | None
    confidence_status: str
    unavailable_reason: str | None = None


class RiskRule(BaseModel):
    rule: str
    points: int
    description: str


class RiskIndicator(BaseModel):
    score: int = Field(ge=0, le=100)
    maximum: int
    category: Literal["low", "moderate", "high"]
    rules_triggered: list[RiskRule]
    method: str


class FeatureImportance(BaseModel):
    feature: str
    importance: float


class PredictionExplanation(BaseModel):
    summary: str
    evidence: list[str]
    classical_global_feature_importance: list[FeatureImportance]
    feature_importance_note: str
    limitations: str


class URLPredictionResponse(BaseModel):
    submitted_url: str
    classification: Literal["phishing", "legitimate", "uncertain"]
    risk_indicator: RiskIndicator
    classical_ml_result: ModelPrediction
    quantum_ml_result: ModelPrediction
    model_disagreement: bool | None
    relevant_url_features: dict[str, int]
    explanation: PredictionExplanation
    model_version: dict[str, str | None]
    scan_timestamp: str


class ScanResponse(URLPredictionResponse):
    scan_id: int


class ScanHistoryResponse(BaseModel):
    items: list[ScanResponse]
    total: int
    limit: int
    offset: int


class DashboardStatsResponse(BaseModel):
    total_scans: int
    phishing_scans: int
    legitimate_scans: int
    uncertain_scans: int
    model_disagreements: int
    risk_categories: dict[str, int]
    latest_scan_at: str | None


class ModelComparisonResponse(BaseModel):
    classical: dict[str, Any]
    quantum: dict[str, Any]
