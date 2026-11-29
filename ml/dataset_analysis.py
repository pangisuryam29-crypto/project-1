"""Inspect source datasets and generate provenance-rich reports and plots."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from ml.dataset_loader import DATASET_SOURCES, PROJECT_ROOT, RAW_DIR
from ml.preprocessing import PROCESSED_DIR, normalize_labels

logger = logging.getLogger(__name__)


def inspect_dataframe(frame: pd.DataFrame, target_column: str) -> dict[str, Any]:
    """Return column, missingness, duplicate, and source-label statistics."""
    if target_column not in frame.columns:
        raise ValueError(f"Target column {target_column!r} is not present.")
    return {
        "record_count": int(len(frame)),
        "column_count": int(len(frame.columns)),
        "columns": [str(column) for column in frame.columns],
        "dtypes": {str(column): str(dtype) for column, dtype in frame.dtypes.items()},
        "missing_values": {
            str(column): int(count)
            for column, count in frame.isna().sum().items()
        },
        "duplicate_records": int(frame.duplicated().sum()),
        "target_column": target_column,
        "source_label_distribution": {
            str(label): int(count)
            for label, count in frame[target_column]
            .value_counts(dropna=False)
            .items()
        },
    }


def generate_dataset_report(
    dataset_name: str,
    raw_csv_path: Path | None = None,
    processed_dir: Path = PROCESSED_DIR,
    raw_dir: Path = RAW_DIR,
) -> dict[str, Any]:
    """Save dataset JSON/Markdown summary and a class/missingness visualization."""
    if dataset_name not in DATASET_SOURCES:
        raise ValueError(f"Unsupported dataset: {dataset_name!r}")

    raw_dir = Path(raw_dir)
    processed_dir = Path(processed_dir)
    raw_csv_path = Path(raw_csv_path or raw_dir / f"{dataset_name}.csv")
    metadata_path = raw_dir / f"{dataset_name}_source.json"
    if not raw_csv_path.is_file():
        raise FileNotFoundError(
            f"Raw dataset not found at {raw_csv_path}. Download it explicitly with "
            f"`python -m ml.dataset_loader --dataset {dataset_name}`."
        )
    if not metadata_path.is_file():
        raise FileNotFoundError(
            f"Source metadata not found at {metadata_path}; re-download the "
            "dataset from the official UCI repository."
        )

    source = json.loads(metadata_path.read_text(encoding="utf-8"))
    raw = pd.read_csv(raw_csv_path)
    target_column = str(source["target_column"])
    inspected = inspect_dataframe(raw, target_column)
    normalized = normalize_labels(raw[target_column], dataset_name)
    usable_labels = normalized.dropna().astype("int8")
    cleaned_path = processed_dir / f"{dataset_name}_cleaned.csv"
    train_path = processed_dir / f"{dataset_name}_train.csv"
    test_path = processed_dir / f"{dataset_name}_test.csv"
    config_path = processed_dir / f"{dataset_name}_preprocessing.json"
    cleaned = pd.read_csv(cleaned_path) if cleaned_path.is_file() else None
    cleaned_count = int(len(cleaned)) if cleaned is not None else None
    cleaned_distribution = None
    if cleaned is not None:
        if "label" not in cleaned.columns or not set(cleaned["label"].unique()).issubset(
            {0, 1}
        ):
            raise ValueError(
                f"Processed dataset {cleaned_path} must contain canonical 0/1 labels."
            )
        cleaned_distribution = {
            "phishing": int((cleaned["label"] == 0).sum()),
            "legitimate": int((cleaned["label"] == 1).sum()),
        }
    train_count = int(len(pd.read_csv(train_path))) if train_path.is_file() else None
    test_count = int(len(pd.read_csv(test_path))) if test_path.is_file() else None
    preprocessing_config = (
        json.loads(config_path.read_text(encoding="utf-8"))
        if config_path.is_file()
        else None
    )
    preprocessing_details = None
    if preprocessing_config is not None:
        detail_keys = (
            "exact_duplicates_detected",
            "duplicates_removed",
            "duplicate_feature_records",
            "rows_missing_target_removed",
            "rows_without_any_feature_removed",
            "dropped_all_missing_features",
            "split_strategy",
            "train_records",
            "test_records",
            "feature_count",
            "overlapping_group_count",
        )
        preprocessing_details = {
            key: preprocessing_config[key]
            for key in detail_keys
            if key in preprocessing_config
        }
    report: dict[str, Any] = {
        "source": source,
        "inspection": inspected,
        "cleaned_record_count": cleaned_count,
        "class_distribution": {
            "phishing": int((usable_labels == 0).sum()),
            "legitimate": int((usable_labels == 1).sum()),
        },
        "cleaned_class_distribution": cleaned_distribution,
        "preprocessing_details": preprocessing_details,
        "train_record_count": train_count,
        "test_record_count": test_count,
        "preprocessing_status": (
            "complete" if cleaned_count is not None else "not_run"
        ),
    }

    processed_dir.mkdir(parents=True, exist_ok=True)
    json_path = processed_dir / f"{dataset_name}_summary.json"
    markdown_path = processed_dir / f"{dataset_name}_summary.md"
    plot_path = processed_dir / f"{dataset_name}_analysis.png"
    json_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    _write_markdown_report(report, markdown_path)
    _write_visualization(report, plot_path)
    report["report_json"] = str(json_path)
    report["report_markdown"] = str(markdown_path)
    report["visualization"] = str(plot_path)
    logger.info(
        "Analyzed %s: %d raw records, source labels=%s",
        dataset_name,
        inspected["record_count"],
        inspected["source_label_distribution"],
    )
    return report


def _write_markdown_report(report: dict[str, Any], path: Path) -> None:
    source = report["source"]
    inspection = report["inspection"]
    missing = {
        column: count
        for column, count in inspection["missing_values"].items()
        if count > 0
    }
    columns = ", ".join(f"`{column}`" for column in inspection["columns"])
    lines = [
        f"# Dataset summary: {source['name']}",
        "",
        f"- **Source:** [UCI Machine Learning Repository]({source['repository_url']})",
        f"- **UCI dataset ID:** {source['uci_id']}",
        f"- **License:** [{source['license']}]({source['license_url']})",
        f"- **Citation:** {source['citation']}",
        f"- **Raw record count:** {inspection['record_count']}",
        f"- **Raw columns:** {inspection['column_count']}",
        f"- **Exact duplicate rows:** {inspection['duplicate_records']}",
        f"- **Target column:** `{inspection['target_column']}`",
        f"- **Source target distribution:** "
        f"`{json.dumps(inspection['source_label_distribution'], ensure_ascii=False)}`",
        f"- **Canonical distribution:** phishing "
        f"{report['class_distribution']['phishing']}, legitimate "
        f"{report['class_distribution']['legitimate']}",
        f"- **Cleaned rows:** {report['cleaned_record_count']}",
        f"- **Cleaned class distribution:** "
        f"`{json.dumps(report['cleaned_class_distribution'], ensure_ascii=False)}`",
        f"- **Preprocessing details:** "
        f"`{json.dumps(report['preprocessing_details'], ensure_ascii=False)}`",
        f"- **Train/test rows:** {report['train_record_count']} / "
        f"{report['test_record_count']}",
        f"- **Preprocessing:** {report['preprocessing_status']}",
        "",
        "## Missing values",
        "",
        json.dumps(missing or "None", indent=2, ensure_ascii=False),
        "",
        "## Columns",
        "",
        columns,
        "",
        "See the accompanying PNG for class distribution and missing-value plots.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def _write_visualization(report: dict[str, Any], path: Path) -> None:
    inspection = report["inspection"]
    raw_distribution = report["class_distribution"]
    cleaned_distribution = report["cleaned_class_distribution"]
    missing = {
        column: count
        for column, count in inspection["missing_values"].items()
        if count > 0
    }
    figure, (class_axis, missing_axis) = plt.subplots(1, 2, figsize=(12, 5))
    class_names = ["phishing", "legitimate"]
    positions = range(len(class_names))
    if cleaned_distribution is None:
        class_axis.bar(
            positions,
            [raw_distribution[name] for name in class_names],
            color=["#d95f59", "#4c9f70"],
            label="Raw",
        )
    else:
        width = 0.38
        class_axis.bar(
            [position - width / 2 for position in positions],
            [raw_distribution[name] for name in class_names],
            width=width,
            color="#4c78a8",
            label="Raw",
        )
        class_axis.bar(
            [position + width / 2 for position in positions],
            [cleaned_distribution[name] for name in class_names],
            width=width,
            color="#f2a541",
            label="Cleaned",
        )
        class_axis.legend()
    class_axis.set_xticks(list(positions), class_names)
    class_axis.set_title("Raw and cleaned class distribution")
    class_axis.set_ylabel("Records")
    class_axis.tick_params(axis="x", rotation=15)
    if missing:
        missing_axis.bar(
            list(missing.keys()),
            list(missing.values()),
            color="#4c78a8",
        )
        missing_axis.tick_params(axis="x", rotation=90)
        missing_axis.set_ylabel("Missing values")
        missing_axis.set_title("Columns with missing values")
    else:
        missing_axis.text(
            0.5,
            0.5,
            "No missing values",
            ha="center",
            va="center",
            transform=missing_axis.transAxes,
        )
        missing_axis.set_title("Missing values")
        missing_axis.set_xticks([])
        missing_axis.set_yticks([])
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=sorted(DATASET_SOURCES), default="phiusiil")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    report = generate_dataset_report(args.dataset)
    print(
        f"Raw records: {report['inspection']['record_count']}; "
        f"class distribution: {report['class_distribution']}; "
        f"report: {report['report_markdown']}; "
        f"visualization: {report['visualization']}"
    )


if __name__ == "__main__":
    main()
