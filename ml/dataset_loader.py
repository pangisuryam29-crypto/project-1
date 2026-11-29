"""Download named phishing datasets from the official UCI ML Repository."""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DatasetSource:
    uci_id: int
    name: str
    repository_url: str
    license: str
    license_url: str
    citation: str
    expected_labels: dict[str, int]


DATASET_SOURCES: dict[str, DatasetSource] = {
    "phiusiil": DatasetSource(
        uci_id=967,
        name="PhiUSIIL Phishing URL (Website)",
        repository_url=(
            "https://archive.ics.uci.edu/dataset/967/"
            "phiusiil+phishing+url+dataset"
        ),
        license="Creative Commons Attribution 4.0 International (CC BY 4.0)",
        license_url="https://creativecommons.org/licenses/by/4.0/",
        citation=(
            "Prasad, A. & Chandra, S. (2024). PhiUSIIL Phishing URL "
            "(Website) [Dataset]. UCI Machine Learning Repository."
        ),
        expected_labels={"0": 0, "1": 1},
    ),
    "phishing_websites": DatasetSource(
        uci_id=327,
        name="Phishing Websites",
        repository_url=(
            "https://archive.ics.uci.edu/dataset/327/phishing+websites"
        ),
        license="Creative Commons Attribution 4.0 International (CC BY 4.0)",
        license_url="https://creativecommons.org/licenses/by/4.0/",
        citation=(
            "Mohammad, R. & McCluskey, L. (2012). Phishing Websites "
            "[Dataset]. UCI Machine Learning Repository. DOI: 10.24432/C51W2X."
        ),
        expected_labels={"-1": 0, "1": 1},
    ),
}


class DatasetDownloadError(RuntimeError):
    """Raised when a requested UCI dataset cannot be downloaded or validated."""


def fetch_uci_dataset(uci_id: int) -> Any:
    """Fetch one dataset by its explicit UCI identifier."""
    from ucimlrepo import fetch_ucirepo

    return fetch_ucirepo(id=uci_id)


def _dataset_frame(fetched: Any) -> pd.DataFrame:
    data = getattr(fetched, "data", None)
    if data is None:
        raise DatasetDownloadError("UCI response did not contain dataset data.")

    original = getattr(data, "original", None)
    if isinstance(original, pd.DataFrame) and not original.empty:
        frame = original.copy()
    else:
        frames = [
            value
            for value in (
                getattr(data, "ids", None),
                getattr(data, "features", None),
                getattr(data, "targets", None),
            )
            if isinstance(value, pd.DataFrame) and not value.empty
        ]
        if not frames:
            raise DatasetDownloadError("UCI response contained no tabular records.")
        frame = pd.concat(frames, axis=1)

    if frame.empty or frame.columns.empty:
        raise DatasetDownloadError("UCI response contained an empty dataset.")
    if frame.columns.duplicated().any():
        raise DatasetDownloadError("UCI response contained duplicate column names.")
    return frame


def _target_column(frame: pd.DataFrame, fetched: Any) -> str:
    targets = getattr(getattr(fetched, "data", None), "targets", None)
    if isinstance(targets, pd.DataFrame) and len(targets.columns) == 1:
        target = str(targets.columns[0])
        if target in frame.columns:
            return target

    metadata = getattr(fetched, "metadata", None)
    target_cols = getattr(metadata, "target_col", None)
    if isinstance(target_cols, str):
        target_cols = [target_cols]
    if target_cols and len(target_cols) == 1 and target_cols[0] in frame.columns:
        return str(target_cols[0])

    candidates = [
        column
        for column in frame.columns
        if str(column).strip().lower() in {"label", "result", "target", "class"}
    ]
    if len(candidates) == 1:
        return str(candidates[0])
    raise DatasetDownloadError(
        "Could not identify exactly one target column in the UCI response."
    )


def download_dataset(
    dataset_name: str,
    raw_dir: Path = RAW_DIR,
) -> tuple[Path, Path]:
    """Download a named UCI dataset and persist its unmodified records and provenance."""
    if dataset_name not in DATASET_SOURCES:
        raise ValueError(
            f"Unsupported dataset {dataset_name!r}; choose from "
            f"{', '.join(sorted(DATASET_SOURCES))}."
        )

    source = DATASET_SOURCES[dataset_name]
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    csv_path = raw_dir / f"{dataset_name}.csv"
    metadata_path = raw_dir / f"{dataset_name}_source.json"

    try:
        fetched = fetch_uci_dataset(source.uci_id)
        frame = _dataset_frame(fetched)
        target = _target_column(frame, fetched)
        distribution = {
            str(label): int(count)
            for label, count in frame[target].value_counts(dropna=False).items()
        }
        source_metadata = {
            "dataset_key": dataset_name,
            "name": source.name,
            "uci_id": source.uci_id,
            "source": "UCI Machine Learning Repository API",
            "repository_url": source.repository_url,
            "license": source.license,
            "license_url": source.license_url,
            "citation": source.citation,
            "record_count": int(len(frame)),
            "target_column": target,
            "source_label_distribution": distribution,
            "columns": [str(column) for column in frame.columns],
        }
        frame.to_csv(csv_path, index=False)
        metadata_path.write_text(
            json.dumps(source_metadata, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
    except Exception as exc:
        logger.exception("Failed to download UCI dataset %s", dataset_name)
        if isinstance(exc, DatasetDownloadError):
            raise
        raise DatasetDownloadError(
            f"Could not download UCI dataset {dataset_name!r} "
            f"(ID {source.uci_id}): {exc}"
        ) from exc

    logger.info(
        "Downloaded %s: %d records; source label distribution: %s; license: %s",
        source.name,
        len(frame),
        distribution,
        source.license,
    )
    return csv_path, metadata_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        choices=sorted(DATASET_SOURCES),
        default="phiusiil",
        help="Explicit UCI dataset to download (no automatic fallback).",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    csv_path, metadata_path = download_dataset(args.dataset)
    print(f"Raw dataset: {csv_path}")
    print(f"Source metadata: {metadata_path}")


if __name__ == "__main__":
    main()
