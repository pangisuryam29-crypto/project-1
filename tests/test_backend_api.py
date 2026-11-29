from __future__ import annotations

import base64
import json
import re
import sqlite3
import zlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from backend.app.api.dependencies import get_scan_repository
from backend.app.api.routes import models as models_route
from backend.app.api.routes import reports as reports_route
from backend.app.api.routes import scan as scan_route
from backend.app.core.settings import get_frontend_origin
from backend.app.database.repository import ScanRepository
from backend.app.main import app
from backend.app.middleware import SlidingWindowRateLimiter
from backend.app.services.report_service import redact_url_for_report


def _result(url: str, classification: str = "phishing") -> dict[str, Any]:
    return {
        "submitted_url": url,
        "classification": classification,
        "risk_indicator": {
            "score": 25,
            "maximum": 100,
            "category": "moderate",
            "rules_triggered": [
                {
                    "rule": "ip_hostname",
                    "points": 25,
                    "description": "IP hostname",
                }
            ],
            "method": "test rule output",
        },
        "classical_ml_result": {
            "available": True,
            "classification": classification,
            "model_version": "test-model",
            "confidence": None,
            "confidence_status": "not calibrated",
        },
        "quantum_ml_result": {
            "available": False,
            "classification": None,
            "model_version": None,
            "confidence": None,
            "confidence_status": "not trained",
            "unavailable_reason": "not_trained",
        },
        "model_disagreement": None,
        "relevant_url_features": {"url_length": len(url)},
        "explanation": {
            "summary": "Test explanation",
            "evidence": ["Test evidence"],
            "classical_global_feature_importance": [],
            "feature_importance_note": "Global only",
            "limitations": "Test only",
        },
        "model_version": {
            "classical": "test-model",
            "quantum": None,
            "feature_schema": "url-only-v1",
        },
        "scan_timestamp": datetime.now(timezone.utc).isoformat(),
    }


def _pdf_visible_text(content: bytes) -> bytes:
    visible_text = []
    for match in re.finditer(rb"stream\r?\n(.*?)endstream", content, re.DOTALL):
        payload = match.group(1).strip()
        if payload.endswith(b"~>"):
            payload = payload[:-2]
        try:
            compressed = base64.a85decode(payload)
            stream = zlib.decompress(compressed)
        except (ValueError, zlib.error):
            continue
        for text in re.findall(rb"\(((?:\\.|[^\\)])*)\)", stream):
            visible_text.append(re.sub(rb"\\([\\()])", rb"\1", text))
    return b" ".join(visible_text)


@pytest.fixture
def api_client(tmp_path: Path):
    repository = ScanRepository(tmp_path / "scans.sqlite3")
    app.dependency_overrides[get_scan_repository] = lambda: repository
    app.state.rate_limit_store = SlidingWindowRateLimiter()
    try:
        with TestClient(app) as client:
            yield client
    finally:
        app.dependency_overrides.pop(get_scan_repository, None)


def test_scan_is_saved_and_history_detail_stats_and_csv_use_database(
    api_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_scan(url: str) -> dict[str, Any]:
        classification = "legitimate" if "good" in url else "phishing"
        result = _result(url, classification)
        if classification == "phishing":
            result["model_disagreement"] = True
            result["classification"] = "uncertain"
            result["risk_indicator"]["category"] = "high"
            result["risk_indicator"]["score"] = 65
        return result

    monkeypatch.setattr(scan_route, "scan_url", fake_scan)

    first = api_client.post("/api/scan", json={"url": "https://bad.example/"})
    second = api_client.post("/api/scan", json={"url": "https://good.example/"})
    history = api_client.get("/api/history?limit=1&offset=0")
    detail = api_client.get(f"/api/history/{first.json()['scan_id']}")
    stats = api_client.get("/api/dashboard/stats")
    csv_report = api_client.get("/api/reports/csv")

    assert first.status_code == second.status_code == 200
    assert history.json()["total"] == 2
    assert len(history.json()["items"]) == 1
    assert history.json()["items"][0]["scan_id"] == second.json()["scan_id"]
    assert detail.json()["submitted_url"] == "https://bad.example/"
    assert stats.json() == {
        "total_scans": 2,
        "phishing_scans": 0,
        "legitimate_scans": 1,
        "uncertain_scans": 1,
        "model_disagreements": 1,
        "risk_categories": {"low": 0, "moderate": 1, "high": 1},
        "latest_scan_at": second.json()["scan_timestamp"],
    }
    assert csv_report.status_code == 200
    assert "text/csv" in csv_report.headers["content-type"]
    assert 'attachment; filename="scan-history.csv"' in csv_report.headers[
        "content-disposition"
    ]
    assert "https://bad.example/" in csv_report.text
    assert api_client.get("/api/history/999").status_code == 404


def test_history_search_and_filters_are_applied_before_pagination(
    api_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_scan(url: str) -> dict[str, Any]:
        if "account" in url:
            result = _result(url, "phishing")
            result["risk_indicator"]["category"] = "high"
            return result
        if "alpha" in url:
            return _result(url, "phishing")
        return _result(url, "legitimate")

    monkeypatch.setattr(scan_route, "scan_url", fake_scan)
    for url in (
        "https://alpha.example/account",
        "https://alpha.example/login",
        "https://beta.example/login",
    ):
        assert api_client.post("/api/scan", json={"url": url}).status_code == 200

    filtered = api_client.get(
        "/api/history",
        params={
            "search": "ALPHA.EXAMPLE",
            "classification": "phishing",
            "risk_category": "high",
            "limit": 1,
        },
    )
    invalid_filter = api_client.get(
        "/api/history",
        params={"classification": "malicious"},
    )
    long_search = api_client.get(
        "/api/history",
        params={"search": "x" * 201},
    )

    assert filtered.status_code == 200
    assert filtered.json()["total"] == 1
    assert filtered.json()["items"][0]["submitted_url"] == (
        "https://alpha.example/account"
    )
    assert invalid_filter.status_code == 422
    assert long_search.status_code == 422


def test_csv_and_pdf_reports_use_real_records_and_redact_sensitive_url_parts(
    api_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    submitted_url = (
        "https://alice:account-secret@example.test/reset/private-token"
        "?access_token=query-secret#fragment-secret"
    )
    monkeypatch.setattr(
        scan_route,
        "scan_url",
        lambda url: _result(url),
    )
    monkeypatch.setattr(
        reports_route,
        "load_model_comparison",
        lambda: {
            "classical": {
                "selection": {
                    "selected_model_name": "Random Forest",
                    "selection_criterion": "training cross-validation ROC-AUC",
                },
                "models": [
                    {
                        "model_name": "Random Forest",
                        "test_accuracy": 0.91,
                        "test_precision_phishing": 0.92,
                        "test_recall_phishing": 0.90,
                        "test_f1_phishing": 0.91,
                        "test_roc_auc_phishing": 0.95,
                    }
                ],
            },
            "quantum": {"models": []},
        },
    )
    scan_response = api_client.post("/api/scan", json={"url": submitted_url})

    csv_report = api_client.get("/api/reports/csv")
    pdf_report = api_client.get("/api/reports/pdf")

    assert scan_response.status_code == 200
    assert csv_report.status_code == 200
    assert "example.test/[path, query, and fragment omitted]" in csv_report.text
    assert pdf_report.status_code == 200
    assert pdf_report.headers["content-type"] == "application/pdf"
    assert 'attachment; filename="scan-history-report.pdf"' in pdf_report.headers[
        "content-disposition"
    ]
    assert pdf_report.content.startswith(b"%PDF-")
    pdf_text = _pdf_visible_text(pdf_report.content)
    for required_content in (
        b"Quantum-Assisted",
        b"Machine Learning",
        b"Scan #1",
        b"phishing",
        b"test-model",
        b"url length",
        b"Test explanation",
        b"Test evidence",
        b"Random Forest",
        b"0.9500",
    ):
        assert required_content in pdf_text
    for secret in (
        b"account-secret",
        b"private-token",
        b"query-secret",
        b"fragment-secret",
    ):
        assert secret not in csv_report.content
        assert secret not in pdf_text
    assert redact_url_for_report(submitted_url) == (
        "https://example.test/[path, query, and fragment omitted]"
    )


def test_pdf_report_requires_saved_scan_records(api_client: TestClient) -> None:
    response = api_client.get("/api/reports/pdf")

    assert response.status_code == 404
    assert response.json()["detail"] == "No saved scans are available for a report."


def test_history_and_report_database_errors_return_service_unavailable(
    api_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def database_failure(self, *args: Any, **kwargs: Any) -> Any:
        raise sqlite3.OperationalError("database unavailable")

    monkeypatch.setattr(ScanRepository, "list_scans", database_failure)
    history = api_client.get("/api/history")

    monkeypatch.setattr(ScanRepository, "list_csv_rows", database_failure)
    csv_report = api_client.get("/api/reports/csv")

    monkeypatch.setattr(ScanRepository, "list_report_scans", database_failure)
    pdf_report = api_client.get("/api/reports/pdf")

    for response in (history, csv_report, pdf_report):
        assert response.status_code == 503
        assert response.json()["detail"] == (
            "The scan-history database is unavailable."
        )


def test_scan_request_validation_and_rate_limit(
    api_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    invalid = api_client.post("/api/scan", json={"url": "ftp://example.com"})
    extra = api_client.post(
        "/api/scan",
        json={"url": "https://example.com", "fetch": True},
    )
    too_long = api_client.post(
        "/api/scan",
        json={"url": "https://example.com/" + "a" * 8192},
    )
    assert invalid.status_code == 422
    assert extra.status_code == 422
    assert too_long.status_code == 422

    app.state.rate_limit_store = SlidingWindowRateLimiter()
    monkeypatch.setattr(scan_route, "scan_url", lambda url: _result(url))
    allowed = [
        api_client.post("/api/scan", json={"url": "https://example.com/"})
        for _ in range(10)
    ]
    limited = api_client.post("/api/scan", json={"url": "https://example.com/"})

    assert all(response.status_code == 200 for response in allowed)
    assert limited.status_code == 429
    assert int(limited.headers["retry-after"]) > 0


def test_comparison_endpoint_reads_generated_evaluation_files(
    api_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    classical_dir = tmp_path / "classical"
    quantum_dir = tmp_path / "quantum"
    classical_dir.mkdir()
    quantum_dir.mkdir()
    (classical_dir / "model_comparison.json").write_text(
        json.dumps({"selection": {"selected_model_key": "rf"}, "models": []}),
        encoding="utf-8",
    )
    (quantum_dir / "quantum_comparison.json").write_text(
        json.dumps({"run": {"shots": 256}, "models": []}),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        models_route,
        "load_model_comparison",
        lambda: {
            "classical": json.loads(
                (classical_dir / "model_comparison.json").read_text(
                    encoding="utf-8"
                )
            ),
            "quantum": json.loads(
                (quantum_dir / "quantum_comparison.json").read_text(
                    encoding="utf-8"
                )
            ),
        },
    )

    response = api_client.get("/api/models/comparison")

    assert response.status_code == 200
    assert response.json()["classical"]["selection"]["selected_model_key"] == "rf"
    assert response.json()["quantum"]["run"]["shots"] == 256


def test_health_and_cors_are_restricted_to_configured_origin(
    api_client: TestClient,
) -> None:
    assert api_client.get("/api/health").json() == {"status": "healthy"}

    origin = get_frontend_origin()
    allowed = api_client.options(
        "/api/scan",
        headers={
            "Origin": origin,
            "Access-Control-Request-Method": "POST",
        },
    )
    rejected = api_client.options(
        "/api/scan",
        headers={
            "Origin": "https://attacker.invalid",
            "Access-Control-Request-Method": "POST",
        },
    )

    assert allowed.status_code == 200
    assert allowed.headers["access-control-allow-origin"] == origin
    assert "access-control-allow-origin" not in rejected.headers


def test_openapi_documents_all_backend_endpoints(api_client: TestClient) -> None:
    response = api_client.get("/openapi.json")

    assert response.status_code == 200
    paths = response.json()["paths"]
    assert {
        "/api/scan",
        "/api/history",
        "/api/history/{scan_id}",
        "/api/dashboard/stats",
        "/api/models/comparison",
        "/api/health",
        "/api/reports/csv",
        "/api/reports/pdf",
    }.issubset(paths)
    csv_types = paths["/api/reports/csv"]["get"]["responses"]["200"]["content"]
    pdf_types = paths["/api/reports/pdf"]["get"]["responses"]["200"]["content"]
    assert set(csv_types) == {"text/csv"}
    assert set(pdf_types) == {"application/pdf"}


def test_health_reports_database_failure_as_service_unavailable(
    api_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def database_failure(self) -> None:
        raise sqlite3.OperationalError("database unavailable")

    monkeypatch.setattr(ScanRepository, "check_connection", database_failure)

    response = api_client.get("/api/health")

    assert response.status_code == 503
    assert response.json()["detail"] == "The scan-history database is unavailable."


def test_scan_returns_service_unavailable_if_classical_model_is_missing(
    api_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def missing_model(url: str) -> dict[str, Any]:
        raise FileNotFoundError("missing model")

    monkeypatch.setattr(scan_route, "scan_url", missing_model)

    response = api_client.post("/api/scan", json={"url": "https://example.com"})

    assert response.status_code == 503
    assert response.json()["detail"] == (
        "The trained classical prediction model is unavailable."
    )

