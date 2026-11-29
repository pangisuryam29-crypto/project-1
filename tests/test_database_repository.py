from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from backend.app.database.repository import ScanRepository


def _result(
    url: str,
    classification: str,
    risk_category: str,
    timestamp: str,
) -> dict[str, Any]:
    return {
        "submitted_url": url,
        "classification": classification,
        "risk_indicator": {
            "score": 40,
            "maximum": 100,
            "category": risk_category,
            "rules_triggered": [],
            "method": "test rule output",
        },
        "model_disagreement": False,
        "model_version": {
            "classical": "classical-test-v1",
            "quantum": "quantum-test-v1",
            "feature_schema": "url-only-v1",
        },
        "scan_timestamp": timestamp,
    }


def test_repository_persists_scan_metadata_and_paginates(
    tmp_path: Path,
) -> None:
    repository = ScanRepository(tmp_path / "scans.sqlite3")
    first_timestamp = datetime(2026, 1, 1, tzinfo=timezone.utc).isoformat()
    second_timestamp = datetime(2026, 1, 2, tzinfo=timezone.utc).isoformat()
    first = repository.create_scan(
        _result(
            "https://alpha.example/first",
            "phishing",
            "high",
            first_timestamp,
        )
    )
    second = repository.create_scan(
        _result(
            "https://beta.example/second",
            "legitimate",
            "low",
            second_timestamp,
        )
    )

    page, total = repository.list_scans(limit=1, offset=0)
    remaining, _ = repository.list_scans(limit=1, offset=1)
    stored = repository.get_scan(first.scan_id)

    assert total == 2
    assert [record.scan_id for record in page] == [second.scan_id]
    assert [record.scan_id for record in remaining] == [first.scan_id]
    assert stored is not None
    assert stored.created_at == first_timestamp
    assert stored.result["model_version"]["classical"] == "classical-test-v1"
    assert repository.list_report_scans()[1].scan_id == first.scan_id


def test_repository_search_escapes_like_wildcards_and_combines_filters(
    tmp_path: Path,
) -> None:
    repository = ScanRepository(tmp_path / "scans.sqlite3")
    timestamp = datetime.now(timezone.utc).isoformat()
    repository.create_scan(
        _result(
            "https://alpha.example/deals%25",
            "phishing",
            "high",
            timestamp,
        )
    )
    repository.create_scan(
        _result(
            "https://alpha.example/account",
            "phishing",
            "moderate",
            timestamp,
        )
    )
    repository.create_scan(
        _result(
            "https://beta.example/login",
            "legitimate",
            "low",
            timestamp,
        )
    )

    matches, total = repository.list_scans(
        limit=10,
        offset=0,
        search="ALPHA.EXAMPLE",
        classification="phishing",
        risk_category="high",
    )
    wildcard_matches, wildcard_total = repository.list_scans(
        limit=10,
        offset=0,
        search="%",
    )

    assert total == 1
    assert matches[0].result["submitted_url"] == "https://alpha.example/deals%25"
    assert wildcard_total == 1
    assert len(wildcard_matches) == 1
