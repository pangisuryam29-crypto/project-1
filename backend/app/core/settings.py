"""Environment-backed settings for the API process."""

from __future__ import annotations

import os
from pathlib import Path
from urllib.parse import urlsplit

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATABASE_PATH = PROJECT_ROOT / "database" / "scan_history.sqlite3"


def get_frontend_origin() -> str:
    """Return one validated browser origin; wildcard CORS is deliberately rejected."""
    origin = os.environ.get("FRONTEND_ORIGIN", "http://127.0.0.1:5500").rstrip("/")
    try:
        parsed = urlsplit(origin)
        parsed.port
    except ValueError as exc:
        raise ValueError("FRONTEND_ORIGIN must be a valid browser origin.") from exc
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.netloc
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.path
        or parsed.query
        or parsed.fragment
        or origin == "*"
    ):
        raise ValueError(
            "FRONTEND_ORIGIN must be one http(s) origin without a path or wildcard."
        )
    return origin


def get_database_path() -> Path:
    """Resolve the persistent scan database path from environment or project default."""
    value = os.environ.get("PHISHING_DATABASE_PATH")
    return Path(value).expanduser() if value else DEFAULT_DATABASE_PATH
