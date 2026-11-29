from pathlib import Path

from fastapi.testclient import TestClient

from backend.app.api.dependencies import get_scan_repository
from backend.app.database.repository import ScanRepository
from backend.app.main import app

client = TestClient(app)


def test_health_endpoint_returns_healthy_status(tmp_path: Path) -> None:
    repository = ScanRepository(tmp_path / "health.sqlite3")
    app.dependency_overrides[get_scan_repository] = lambda: repository
    try:
        response = client.get("/api/health")
    finally:
        app.dependency_overrides.pop(get_scan_repository, None)

    assert response.status_code == 200
    assert response.json() == {"status": "healthy"}
