from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.app.api.routes import prediction as prediction_route
from backend.app.main import app
from backend.app.services import prediction_service
from ml.url_features import FEATURE_NAMES
from ml.url_validator import URLValidationError

client = TestClient(app)


class _ClassicalEstimator:
    classes_ = np.array([0, 1])
    feature_importances_ = np.arange(1, len(FEATURE_NAMES) + 1, dtype="float64")

    def __init__(self, prediction: int) -> None:
        self.prediction = prediction

    def predict(self, features) -> np.ndarray:
        return np.array([self.prediction])


class _QuantumEstimator:
    classes_ = np.array([0, 1])

    def __init__(self, margin: float) -> None:
        self.margin = margin

    def decision_function(self, features: np.ndarray) -> np.ndarray:
        return np.array([self.margin])


class _Scaler:
    n_features_in_ = 4

    def transform(self, features) -> np.ndarray:
        return features.to_numpy(dtype="float64")


def _patch_classical(monkeypatch: pytest.MonkeyPatch, prediction: int = 0) -> None:
    monkeypatch.setattr(
        prediction_service,
        "load_classical_model",
        lambda *args, **kwargs: (
            _ClassicalEstimator(prediction),
            {
                "model_key": "test_model",
                "random_state": 42,
            },
        ),
    )


def test_scan_returns_agreement_risk_features_and_uncalibrated_confidence_status(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _patch_classical(monkeypatch, prediction=0)
    monkeypatch.setattr(
        prediction_service,
        "load_quantum_model",
        lambda model_dir: (
            _QuantumEstimator(-1.0),
            _Scaler(),
            {"model_schema_version": "quantum-qsvc-v1", "random_state": 42},
        ),
    )
    (tmp_path / "qsvc.joblib").touch()
    (tmp_path / "qsvc.json").touch()

    result = prediction_service.scan_url(
        "https://secure-login.example/account",
        quantum_model_dir=tmp_path,
    )

    assert result["classification"] == "phishing"
    assert result["model_disagreement"] is False
    assert result["classical_ml_result"]["confidence"] is None
    assert result["quantum_ml_result"]["confidence"] is None
    assert result["risk_indicator"]["score"] >= 0
    assert tuple(result["relevant_url_features"]) == FEATURE_NAMES
    assert result["model_version"]["classical"] == "test_model:url-only-v1:seed-42"
    assert result["scan_timestamp"].endswith("+00:00")


def test_scan_marks_model_disagreement_uncertain(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _patch_classical(monkeypatch, prediction=0)
    monkeypatch.setattr(
        prediction_service,
        "load_quantum_model",
        lambda model_dir: (
            _QuantumEstimator(1.0),
            _Scaler(),
            {"model_schema_version": "quantum-qsvc-v1", "random_state": 42},
        ),
    )
    (tmp_path / "qsvc.joblib").touch()
    (tmp_path / "qsvc.json").touch()

    result = prediction_service.scan_url(
        "https://example.com/",
        quantum_model_dir=tmp_path,
    )

    assert result["classification"] == "uncertain"
    assert result["model_disagreement"] is True
    assert "disagree" in result["explanation"]["summary"]


def test_scan_uses_classical_result_when_quantum_model_is_not_trained(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _patch_classical(monkeypatch, prediction=1)

    result = prediction_service.scan_url(
        "https://example.com/",
        quantum_model_dir=tmp_path,
    )

    assert result["classification"] == "legitimate"
    assert result["model_disagreement"] is None
    assert result["quantum_ml_result"]["available"] is False
    assert result["quantum_ml_result"]["unavailable_reason"] == "not_trained"


def test_risk_indicator_is_rule_based_and_https_does_not_reduce_score() -> None:
    features = {
        "hostname_is_ip": 0,
        "has_userinfo": 0,
        "has_https_token_in_hostname": 0,
        "has_punycode_hostname": 0,
        "has_many_subdomains": 0,
        "has_double_slash_path": 0,
        "url_length": 20,
        "https_scheme": 1,
    }

    first = prediction_service._risk_indicator(features)
    features["https_scheme"] = 0
    second = prediction_service._risk_indicator(features)

    assert second["score"] == first["score"] + 10
    assert second["category"] == "low"


def test_prediction_api_rejects_bad_urls_and_forbidden_request_fields() -> None:
    invalid = client.post("/api/predict", json={"url": "javascript:alert(1)"})
    extra = client.post(
        "/api/predict",
        json={"url": "https://example.com", "fetch": True},
    )

    assert invalid.status_code == 422
    assert extra.status_code == 422


def test_prediction_api_returns_model_unavailable_status(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def no_classical_model(url: str) -> dict:
        raise FileNotFoundError("no model")

    monkeypatch.setattr(prediction_route, "scan_url", no_classical_model)
    response = client.post("/api/predict", json={"url": "https://example.com"})

    assert response.status_code == 503
    assert response.json()["detail"] == (
        "The trained classical prediction model is unavailable."
    )


def test_service_rejects_invalid_url_before_model_loading(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def should_not_load(*args, **kwargs):
        raise AssertionError("Invalid input must be rejected before model loading.")

    monkeypatch.setattr(prediction_service, "load_classical_model", should_not_load)
    with pytest.raises(URLValidationError):
        prediction_service.scan_url("not a URL")
