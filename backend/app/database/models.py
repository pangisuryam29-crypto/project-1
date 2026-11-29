"""Typed database records returned by the scan-history repository."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ScanRecord:
    scan_id: int
    created_at: str
    result: dict[str, Any]

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> ScanRecord:
        return cls(
            scan_id=int(row["id"]),
            created_at=str(row["created_at"]),
            result=json.loads(row["result_json"]),
        )

    def as_response(self) -> dict[str, Any]:
        return {"scan_id": self.scan_id, **self.result}
