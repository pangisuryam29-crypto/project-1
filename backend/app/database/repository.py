"""SQLite repository for persisted URL scan results and dashboard statistics."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from backend.app.database.models import ScanRecord


class ScanRepository:
    """Create and query the local scan-history database."""

    def __init__(self, database_path: Path) -> None:
        self.database_path = Path(database_path)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.database_path, timeout=10)
        try:
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA foreign_keys = ON")
            connection.execute("PRAGMA busy_timeout = 10000")
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def initialize(self) -> None:
        with self._connect() as connection:
            connection.execute("PRAGMA journal_mode = WAL")
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS scans (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    submitted_url TEXT NOT NULL,
                    classification TEXT NOT NULL
                        CHECK (classification IN ('phishing', 'legitimate', 'uncertain')),
                    risk_score INTEGER NOT NULL CHECK (risk_score BETWEEN 0 AND 100),
                    risk_category TEXT NOT NULL
                        CHECK (risk_category IN ('low', 'moderate', 'high')),
                    model_disagreement INTEGER
                        CHECK (model_disagreement IN (0, 1) OR model_disagreement IS NULL),
                    result_json TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_scans_created_at
                    ON scans(created_at DESC);
                CREATE INDEX IF NOT EXISTS idx_scans_classification
                    ON scans(classification, id DESC);
                CREATE INDEX IF NOT EXISTS idx_scans_risk_category
                    ON scans(risk_category, id DESC);
                """
            )

    def check_connection(self) -> None:
        with self._connect() as connection:
            connection.execute("SELECT 1").fetchone()

    def create_scan(self, result: dict[str, Any]) -> ScanRecord:
        created_at = str(result["scan_timestamp"])
        risk = result["risk_indicator"]
        disagreement = result["model_disagreement"]
        with self._connect() as connection:
            cursor = connection.execute(
                """
                INSERT INTO scans (
                    created_at, submitted_url, classification, risk_score,
                    risk_category, model_disagreement, result_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    created_at,
                    result["submitted_url"],
                    result["classification"],
                    int(risk["score"]),
                    risk["category"],
                    None if disagreement is None else int(disagreement),
                    json.dumps(result, ensure_ascii=False, separators=(",", ":")),
                ),
            )
            scan_id = int(cursor.lastrowid)
        record = self.get_scan(scan_id)
        if record is None:
            raise RuntimeError("Newly inserted scan could not be read back.")
        return record

    def get_scan(self, scan_id: int) -> ScanRecord | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT id, created_at, result_json FROM scans WHERE id = ?",
                (scan_id,),
            ).fetchone()
        return ScanRecord.from_row(row) if row is not None else None

    def list_scans(
        self,
        limit: int,
        offset: int,
        search: str | None = None,
        classification: str | None = None,
        risk_category: str | None = None,
    ) -> tuple[list[ScanRecord], int]:
        conditions: list[str] = []
        parameters: list[Any] = []
        if search:
            escaped_search = (
                search.replace("\\", "\\\\")
                .replace("%", "\\%")
                .replace("_", "\\_")
            )
            conditions.append("submitted_url LIKE ? ESCAPE '\\'")
            parameters.append(f"%{escaped_search}%")
        if classification:
            conditions.append("classification = ?")
            parameters.append(classification)
        if risk_category:
            conditions.append("risk_category = ?")
            parameters.append(risk_category)
        where_clause = f" WHERE {' AND '.join(conditions)}" if conditions else ""

        with self._connect() as connection:
            total = int(
                connection.execute(
                    f"SELECT COUNT(*) FROM scans{where_clause}", parameters
                ).fetchone()[0]
            )
            rows = connection.execute(
                f"""
                SELECT id, created_at, result_json
                FROM scans{where_clause} ORDER BY id DESC LIMIT ? OFFSET ?
                """,
                (*parameters, limit, offset),
            ).fetchall()
        return [ScanRecord.from_row(row) for row in rows], total

    def list_report_scans(self) -> list[ScanRecord]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT id, created_at, result_json
                FROM scans ORDER BY id DESC
                """
            ).fetchall()
        return [ScanRecord.from_row(row) for row in rows]

    def dashboard_stats(self) -> dict[str, Any]:
        with self._connect() as connection:
            summary = connection.execute(
                """
                SELECT
                    COUNT(*) AS total_scans,
                    SUM(CASE WHEN classification = 'phishing' THEN 1 ELSE 0 END)
                        AS phishing_scans,
                    SUM(CASE WHEN classification = 'legitimate' THEN 1 ELSE 0 END)
                        AS legitimate_scans,
                    SUM(CASE WHEN classification = 'uncertain' THEN 1 ELSE 0 END)
                        AS uncertain_scans,
                    SUM(CASE WHEN model_disagreement = 1 THEN 1 ELSE 0 END)
                        AS model_disagreements,
                    MAX(created_at) AS latest_scan_at
                FROM scans
                """
            ).fetchone()
            risk_rows = connection.execute(
                "SELECT risk_category, COUNT(*) AS count FROM scans GROUP BY risk_category"
            ).fetchall()
        return {
            "total_scans": int(summary["total_scans"] or 0),
            "phishing_scans": int(summary["phishing_scans"] or 0),
            "legitimate_scans": int(summary["legitimate_scans"] or 0),
            "uncertain_scans": int(summary["uncertain_scans"] or 0),
            "model_disagreements": int(summary["model_disagreements"] or 0),
            "risk_categories": {
                category: 0 for category in ("low", "moderate", "high")
            }
            | {str(row["risk_category"]): int(row["count"]) for row in risk_rows},
            "latest_scan_at": summary["latest_scan_at"],
        }

    def list_csv_rows(self) -> list[tuple[Any, ...]]:
        """Return persisted CSV fields before the HTTP response starts streaming."""
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT id, created_at, submitted_url, classification,
                       risk_category, risk_score, model_disagreement
                FROM scans ORDER BY id DESC
                """
            ).fetchall()
        return [tuple(row) for row in rows]
