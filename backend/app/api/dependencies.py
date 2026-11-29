"""FastAPI dependencies for service access."""

from fastapi import Request

from backend.app.core.settings import get_database_path
from backend.app.database.repository import ScanRepository


def get_scan_repository(request: Request) -> ScanRepository:
    repository = getattr(request.app.state, "scan_repository", None)
    if repository is None:
        repository = ScanRepository(get_database_path())
        request.app.state.scan_repository = repository
    return repository
