from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app.api.dependencies import get_scan_repository
from backend.app.database.repository import ScanRepository
from backend.app.main import app
from backend.app.middleware import SlidingWindowRateLimiter
from ml.classical_train import DEFAULT_MODEL_DIR as CLASSICAL_MODEL_DIR
from ml.url_features import FEATURE_NAMES
from quantum_ml.quantum_config import DEFAULT_MODEL_DIR as QUANTUM_MODEL_DIR


def test_real_models_scan_and_export_through_isolated_database(
    tmp_path: Path,
) -> None:
    required_classical_artifacts = (
        CLASSICAL_MODEL_DIR / "model_comparison.json",
        CLASSICAL_MODEL_DIR / "random_forest.joblib",
        CLASSICAL_MODEL_DIR / "random_forest.json",
    )
    if not all(path.is_file() for path in required_classical_artifacts):
        pytest.skip("Train the classical models before running this integration test.")

    repository = ScanRepository(tmp_path / "integration.sqlite3")
    previous_overrides = app.dependency_overrides.copy()
    previous_rate_limiter = getattr(app.state, "rate_limit_store", None)
    app.dependency_overrides[get_scan_repository] = lambda: repository
    app.state.rate_limit_store = SlidingWindowRateLimiter()

    try:
        with TestClient(app) as client:
            scan = client.post(
                "/api/scan",
                json={"url": "https://example.com/account"},
            )
            assert scan.status_code == 200
            result = scan.json()
            scan_id = result["scan_id"]

            assert result["classical_ml_result"]["available"] is True
            assert tuple(result["relevant_url_features"]) == FEATURE_NAMES
            assert result["classification"] in {
                "phishing",
                "legitimate",
                "uncertain",
            }

            quantum_artifacts = (
                QUANTUM_MODEL_DIR / "qsvc.joblib",
                QUANTUM_MODEL_DIR / "qsvc.json",
            )
            quantum_available = all(path.is_file() for path in quantum_artifacts)
            assert result["quantum_ml_result"]["available"] is quantum_available

            detail = client.get(f"/api/history/{scan_id}")
            history = client.get("/api/history", params={"limit": 10})
            stats = client.get("/api/dashboard/stats")
            comparison = client.get("/api/models/comparison")
            csv_report = client.get("/api/reports/csv")
            pdf_report = client.get("/api/reports/pdf")

            assert detail.status_code == 200
            assert detail.json()["submitted_url"] == "https://example.com/account"
            assert history.status_code == 200
            assert history.json()["total"] == 1
            assert history.json()["items"][0]["scan_id"] == scan_id
            assert stats.status_code == 200
            assert stats.json()["total_scans"] == 1
            assert comparison.status_code == 200
            assert comparison.json()["classical"]["models"]
            assert csv_report.status_code == 200
            assert (
                "https://example.com/[path, query, and fragment omitted]"
                in csv_report.text
            )
            assert pdf_report.status_code == 200
            assert pdf_report.content.startswith(b"%PDF-")
    finally:
        app.dependency_overrides.clear()
        app.dependency_overrides.update(previous_overrides)
        if previous_rate_limiter is None:
            delattr(app.state, "rate_limit_store")
        else:
            app.state.rate_limit_store = previous_rate_limiter
