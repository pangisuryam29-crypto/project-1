"""Clean UCI phishing data and create leakage-aware train/test datasets."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
from collections import Counter
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import pandas as pd
from sklearn.model_selection import (
    GroupShuffleSplit,
    StratifiedGroupKFold,
    train_test_split,
)

from ml.dataset_loader import DATASET_SOURCES, PROJECT_ROOT, RAW_DIR

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
logger = logging.getLogger(__name__)
IDENTIFIER_COLUMNS = {
    "filename",
    "id",
    "url",
    "domain",
    "hostname",
    "host",
    "website",
    "title",
}


class DatasetValidationError(ValueError):
    """Raised when a dataset has invalid labels or an unusable feature table."""


def normalize_labels(labels: pd.Series, dataset_name: str) -> pd.Series:
    """Map known source labels to phishing=0 and legitimate=1, rejecting unknowns."""
    if dataset_name not in DATASET_SOURCES:
        raise ValueError(f"Unsupported dataset: {dataset_name!r}")

    source_mapping = DATASET_SOURCES[dataset_name].expected_labels
    label_mapping = {
        **source_mapping,
        "phishing": 0,
        "phish": 0,
        "malicious": 0,
        "legitimate": 1,
        "legit": 1,
        "benign": 1,
    }

    def normalize(value: Any) -> Any:
        if pd.isna(value):
            return pd.NA
        key = str(value).strip().lower()
        if key in label_mapping:
            return label_mapping[key]
        if re.fullmatch(r"[+-]?\d+\.0+", key):
            key = key.split(".", maxsplit=1)[0]
            if key in label_mapping:
                return label_mapping[key]
        raise DatasetValidationError(
            f"Unsupported label {value!r} for {dataset_name!r}; "
            "expected the official UCI target classes."
        )

    return labels.map(normalize).astype("Int64")


def _find_target_column(frame: pd.DataFrame, dataset_name: str) -> str:
    expected = "label" if dataset_name == "phiusiil" else "Result"
    if expected in frame.columns:
        return expected
    candidates = [
        str(column)
        for column in frame.columns
        if str(column).strip().lower() in {"label", "result", "target", "class"}
    ]
    if len(candidates) != 1:
        raise DatasetValidationError(
            f"Expected one target column ({expected!r}); found {candidates}."
        )
    return candidates[0]


def _domain_groups(frame: pd.DataFrame) -> tuple[pd.Series | None, str | None]:
    columns = {str(column).strip().lower(): str(column) for column in frame.columns}
    for candidate in ("domain", "hostname", "host"):
        column = columns.get(candidate)
        if column:
            groups = frame[column].astype("string").str.strip().str.lower()
            missing = groups.isna() | groups.eq("")
            groups.loc[missing] = [
                f"__missing_domain_row_{index}" for index in frame.index[missing]
            ]
            return groups.reset_index(drop=True), column

    url_column = columns.get("url")
    if url_column:
        def hostname(value: Any) -> str | None:
            if pd.isna(value) or not str(value).strip():
                return None
            parsed = urlsplit(str(value).strip())
            host = parsed.hostname
            if host:
                return host.lower()
            return urlsplit(f"//{value}").hostname

        hosts = frame[url_column].map(hostname).astype("string")
        missing = hosts.isna() | hosts.eq("")
        hosts.loc[missing] = [
            f"__missing_domain_row_{index}" for index in frame.index[missing]
        ]
        return hosts.reset_index(drop=True), url_column
    return None, None


def _encode_from_training(
    train_features: pd.DataFrame,
    test_features: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    train = train_features.copy()
    test = test_features.copy()
    numeric_columns = train.select_dtypes(include="number").columns.tolist()
    categorical_columns = [column for column in train.columns if column not in numeric_columns]

    train_numeric = train[numeric_columns].apply(pd.to_numeric, errors="coerce")
    test_numeric = test[numeric_columns].apply(pd.to_numeric, errors="coerce")
    medians = train_numeric.median()
    usable_numeric = medians.index[medians.notna()].tolist()
    train_numeric = train_numeric[usable_numeric].fillna(medians[usable_numeric])
    test_numeric = test_numeric[usable_numeric].fillna(medians[usable_numeric])

    if categorical_columns:
        train_categorical = train[categorical_columns].astype("string").fillna(
            "__missing__"
        )
        test_categorical = test[categorical_columns].astype("string").fillna(
            "__missing__"
        )
        train_encoded = pd.get_dummies(train_categorical, dtype="int8")
        test_encoded = pd.get_dummies(test_categorical, dtype="int8")
        test_encoded = test_encoded.reindex(
            columns=train_encoded.columns,
            fill_value=0,
        )
    else:
        train_encoded = pd.DataFrame(index=train.index)
        test_encoded = pd.DataFrame(index=test.index)

    train_result = pd.concat(
        [train_numeric.reset_index(drop=True), train_encoded.reset_index(drop=True)],
        axis=1,
    )
    test_result = pd.concat(
        [test_numeric.reset_index(drop=True), test_encoded.reset_index(drop=True)],
        axis=1,
    )
    if train_result.empty or train_result.shape[1] == 0:
        raise DatasetValidationError("No usable model features remain after cleaning.")

    config = {
        "numeric_features": usable_numeric,
        "categorical_features": categorical_columns,
        "dropped_all_missing_numeric_features": [
            column for column in numeric_columns if column not in usable_numeric
        ],
        "numeric_imputation": {
            str(column): float(value) for column, value in medians.items()
            if column in usable_numeric
        },
        "encoded_feature_columns": train_result.columns.astype(str).tolist(),
    }
    return train_result, test_result, config


def preprocess_dataset(
    dataset_name: str,
    raw_csv_path: Path | None = None,
    processed_dir: Path = PROCESSED_DIR,
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict[str, Any]:
    """Validate, clean, encode, and split a named UCI phishing dataset."""
    if dataset_name not in DATASET_SOURCES:
        raise ValueError(
            f"Unsupported dataset {dataset_name!r}; choose from "
            f"{', '.join(sorted(DATASET_SOURCES))}."
        )
    if not 0 < test_size < 1:
        raise ValueError("test_size must be greater than 0 and less than 1.")

    raw_csv_path = Path(raw_csv_path or RAW_DIR / f"{dataset_name}.csv")
    if not raw_csv_path.is_file():
        raise FileNotFoundError(
            f"Raw dataset not found at {raw_csv_path}. Download it explicitly with "
            f"`python -m ml.dataset_loader --dataset {dataset_name}`."
        )

    frame = pd.read_csv(raw_csv_path)
    if frame.empty:
        raise DatasetValidationError("The raw dataset contains no records.")
    target_column = _find_target_column(frame, dataset_name)
    missing_before = {
        str(column): int(count)
        for column, count in frame.isna().sum().items()
        if count > 0
    }
    duplicates_detected = int(frame.duplicated().sum())
    frame = frame.reset_index(drop=True)
    normalized = normalize_labels(frame[target_column], dataset_name)
    missing_target_count = int(normalized.isna().sum())
    keep = normalized.notna()
    frame = frame.loc[keep].reset_index(drop=True)
    labels = normalized.loc[keep].astype("int8").reset_index(drop=True)

    groups, group_column = _domain_groups(frame)
    excluded = {
        str(column)
        for column in frame.columns
        if str(column).strip().lower() in IDENTIFIER_COLUMNS
    }
    excluded.add(target_column)
    feature_columns = [column for column in frame.columns if column not in excluded]
    features = frame[feature_columns].copy()
    duplicate_feature_records = int(features.duplicated().sum())
    all_missing_columns = features.columns[features.isna().all()].tolist()
    features = features.drop(columns=all_missing_columns)

    nonempty = ~features.isna().all(axis=1)
    feature_rows_dropped = int((~nonempty).sum())
    features = features.loc[nonempty].reset_index(drop=True)
    labels = labels.loc[nonempty].reset_index(drop=True)
    if groups is not None:
        groups = groups.loc[nonempty].reset_index(drop=True)
    elif duplicate_feature_records:
        groups = pd.util.hash_pandas_object(
            features,
            index=False,
        ).astype("string")
        group_column = "feature_vector"
    if features.empty:
        raise DatasetValidationError("No usable feature records remain after cleaning.")
    if labels.nunique() != 2:
        raise DatasetValidationError(
            "Both phishing and legitimate examples must remain after cleaning."
        )

    row_indices = range(len(features))
    if groups is not None and groups.nunique() > 1:
        if group_column == "feature_vector":
            n_splits = round(1 / test_size)
            if n_splits < 2 or n_splits > groups.nunique():
                raise DatasetValidationError(
                    "Cannot create a grouped train/test split for repeated "
                    "feature vectors with this test_size."
                )
            splitter = StratifiedGroupKFold(
                n_splits=n_splits,
                shuffle=True,
                random_state=random_state,
            )
            train_indices, test_indices = next(
                splitter.split(features, labels, groups=groups)
            )
            split_strategy = "stratified_group_split:identical_feature_vectors"
        else:
            splitter = GroupShuffleSplit(
                n_splits=1,
                test_size=test_size,
                random_state=random_state,
            )
            train_indices, test_indices = next(
                splitter.split(features, labels, groups=groups)
            )
            split_strategy = f"group_shuffle_split:{group_column}"
    else:
        train_indices, test_indices = train_test_split(
            list(row_indices),
            test_size=test_size,
            random_state=random_state,
            stratify=labels,
        )
        split_strategy = "stratified_random_split:no_domain_available"

    train_x, test_x, encoding_config = _encode_from_training(
        features.iloc[train_indices],
        features.iloc[test_indices],
    )
    y_train = labels.iloc[train_indices].reset_index(drop=True)
    y_test = labels.iloc[test_indices].reset_index(drop=True)
    train_frame = train_x.copy()
    test_frame = test_x.copy()
    train_frame["label"] = y_train
    test_frame["label"] = y_test

    if groups is not None:
        train_groups = set(groups.iloc[train_indices].astype(str))
        test_groups = set(groups.iloc[test_indices].astype(str))
        overlapping_groups = train_groups.intersection(test_groups)
        if overlapping_groups:
            raise DatasetValidationError(
                "Domain leakage detected: a domain appears in both data splits."
            )
        train_group_count = len(train_groups)
        test_group_count = len(test_groups)
        overlapping_group_count = 0
    else:
        train_group_count = None
        test_group_count = None
        overlapping_group_count = None

    processed_dir = Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)
    cleaned_path = processed_dir / f"{dataset_name}_cleaned.csv"
    train_path = processed_dir / f"{dataset_name}_train.csv"
    test_path = processed_dir / f"{dataset_name}_test.csv"
    config_path = processed_dir / f"{dataset_name}_preprocessing.json"

    cleaned = features.copy()
    cleaned["label"] = labels
    cleaned.to_csv(cleaned_path, index=False)
    train_frame.to_csv(train_path, index=False)
    test_frame.to_csv(test_path, index=False)

    class_distribution = {
        "phishing": int((labels == 0).sum()),
        "legitimate": int((labels == 1).sum()),
    }
    config = {
        "dataset": dataset_name,
        "source": DATASET_SOURCES[dataset_name].repository_url,
        "label_mapping": {"0": "phishing", "1": "legitimate"},
        "target_column": target_column,
        "dropped_identifier_columns": sorted(excluded - {target_column}),
        "dropped_all_missing_features": [str(column) for column in all_missing_columns],
        "exact_duplicates_detected": duplicates_detected,
        "duplicates_removed": 0,
        "duplicate_feature_records": duplicate_feature_records,
        "rows_missing_target_removed": missing_target_count,
        "rows_without_any_feature_removed": feature_rows_dropped,
        "missing_values_before_cleaning": missing_before,
        "class_distribution_after_cleaning": class_distribution,
        "split_strategy": split_strategy,
        "train_group_count": train_group_count,
        "test_group_count": test_group_count,
        "overlapping_group_count": overlapping_group_count,
        "test_size_requested": test_size,
        "random_state": random_state,
        "train_records": int(len(train_frame)),
        "test_records": int(len(test_frame)),
        "feature_count": int(train_x.shape[1]),
        **encoding_config,
    }
    config_path.write_text(
        json.dumps(config, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    logger.info(
        "Preprocessed %s: %d records (%d train, %d test), labels=%s, split=%s",
        dataset_name,
        len(cleaned),
        len(train_frame),
        len(test_frame),
        class_distribution,
        split_strategy,
    )
    return {
        **config,
        "cleaned_path": cleaned_path,
        "train_path": train_path,
        "test_path": test_path,
        "config_path": config_path,
    }


def prepare_url_only_training_data(
    dataset_name: str,
    raw_csv_path: Path | None = None,
    processed_dir: Path = PROCESSED_DIR,
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict[str, Any]:
    """Create URL-only model datasets using the exact runtime extractor schema."""
    if dataset_name not in DATASET_SOURCES:
        raise ValueError(f"Unsupported dataset: {dataset_name!r}")
    if not 0 < test_size < 1:
        raise ValueError("test_size must be greater than 0 and less than 1.")

    raw_csv_path = Path(raw_csv_path or RAW_DIR / f"{dataset_name}.csv")
    if not raw_csv_path.is_file():
        raise FileNotFoundError(
            f"Raw dataset not found at {raw_csv_path}. Download it explicitly with "
            f"`python -m ml.dataset_loader --dataset {dataset_name}`."
        )

    frame = pd.read_csv(raw_csv_path)
    if frame.empty:
        raise DatasetValidationError("The raw dataset contains no records.")
    url_columns = [
        str(column)
        for column in frame.columns
        if str(column).strip().lower() == "url"
    ]
    if len(url_columns) != 1:
        raise DatasetValidationError(
            f"Dataset {dataset_name!r} must contain exactly one URL column "
            "to build URL-only training data."
        )

    from ml.url_features import (
        FEATURE_NAMES,
        FEATURE_SCHEMA_VERSION,
        extract_url_features,
    )
    from ml.url_validator import URLValidationError

    target_column = _find_target_column(frame, dataset_name)
    labels = normalize_labels(frame[target_column], dataset_name)
    keep = labels.notna() & frame[url_columns[0]].notna()
    rows_without_target_or_url = int((~keep).sum())
    source_row_indices = frame.index[keep].tolist()
    frame = frame.loc[keep].reset_index(drop=True)
    labels = labels.loc[keep].astype("int8").reset_index(drop=True)
    if frame.empty:
        raise DatasetValidationError("No rows with both URL and target labels remain.")

    feature_rows: list[dict[str, int]] = []
    valid_positions: list[int] = []
    invalid_url_rows: list[int] = []
    invalid_url_reasons: Counter[str] = Counter()
    for position, (source_row_index, url) in enumerate(
        zip(source_row_indices, frame[url_columns[0]])
    ):
        try:
            feature_rows.append(extract_url_features(str(url)))
        except URLValidationError as exc:
            invalid_url_rows.append(int(source_row_index))
            invalid_url_reasons[str(exc)] += 1
            continue
        valid_positions.append(position)

    frame = frame.iloc[valid_positions].reset_index(drop=True)
    labels = labels.iloc[valid_positions].reset_index(drop=True)
    if not feature_rows:
        raise DatasetValidationError("No valid URLs remain for URL-only training.")

    features = pd.DataFrame(feature_rows, columns=FEATURE_NAMES)
    if features.columns.tolist() != list(FEATURE_NAMES):
        raise DatasetValidationError(
            "URL dataset feature columns do not match the extractor schema."
        )

    groups, group_column = _domain_groups(frame)
    if groups is not None and groups.nunique() > 1:
        splitter = GroupShuffleSplit(
            n_splits=1,
            test_size=test_size,
            random_state=random_state,
        )
        train_indices, test_indices = next(
            splitter.split(features, labels, groups=groups)
        )
        split_strategy = f"group_shuffle_split:{group_column}"
        train_groups = set(groups.iloc[train_indices].astype(str))
        test_groups = set(groups.iloc[test_indices].astype(str))
        overlapping_group_count = len(train_groups.intersection(test_groups))
        if overlapping_group_count:
            raise DatasetValidationError(
                "Domain leakage detected in URL-only training data."
            )
        train_group_count = len(train_groups)
        test_group_count = len(test_groups)
    else:
        train_indices, test_indices = train_test_split(
            list(range(len(features))),
            test_size=test_size,
            random_state=random_state,
            stratify=labels,
        )
        split_strategy = "stratified_random_split:no_domain_available"
        train_group_count = None
        test_group_count = None
        overlapping_group_count = None

    cleaned = features.copy()
    cleaned["label"] = labels
    train_frame = features.iloc[train_indices].reset_index(drop=True)
    train_frame["label"] = labels.iloc[train_indices].reset_index(drop=True)
    test_frame = features.iloc[test_indices].reset_index(drop=True)
    test_frame["label"] = labels.iloc[test_indices].reset_index(drop=True)
    if groups is None:
        group_values = pd.Series(
            [f"row:{index}" for index in range(len(features))],
            dtype="string",
        )
    else:
        group_values = groups.astype("string").reset_index(drop=True)

    def hashed_groups(indices: Any) -> pd.DataFrame:
        values = group_values.iloc[indices]
        hashes = values.map(
            lambda value: hashlib.sha256(str(value).encode("utf-8")).hexdigest()
        )
        return hashes.reset_index(drop=True).rename("group_id").to_frame()

    processed_dir = Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)

    cleaned_path = processed_dir / f"{dataset_name}_url_features_cleaned.csv"
    train_path = processed_dir / f"{dataset_name}_url_features_train.csv"
    test_path = processed_dir / f"{dataset_name}_url_features_test.csv"
    train_groups_path = (
        processed_dir / f"{dataset_name}_url_features_train_groups.csv"
    )
    test_groups_path = (
        processed_dir / f"{dataset_name}_url_features_test_groups.csv"
    )
    config_path = processed_dir / f"{dataset_name}_url_features_preprocessing.json"
    cleaned.to_csv(cleaned_path, index=False)
    train_frame.to_csv(train_path, index=False)
    test_frame.to_csv(test_path, index=False)
    train_group_frame = hashed_groups(train_indices)
    test_group_frame = hashed_groups(test_indices)
    if set(train_group_frame["group_id"]).intersection(test_group_frame["group_id"]):
        raise DatasetValidationError(
            "Domain leakage detected in URL-only group sidecar files."
        )
    train_group_frame.to_csv(train_groups_path, index=False)
    test_group_frame.to_csv(test_groups_path, index=False)

    class_distribution = {
        "phishing": int((labels == 0).sum()),
        "legitimate": int((labels == 1).sum()),
    }
    config = {
        "dataset": dataset_name,
        "source": DATASET_SOURCES[dataset_name].repository_url,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "feature_columns": list(FEATURE_NAMES),
        "group_source": group_column or "unique_record",
        "group_id_hash": "sha256",
        "target_column": target_column,
        "label_mapping": {"0": "phishing", "1": "legitimate"},
        "rows_without_target_or_url_removed": rows_without_target_or_url,
        "invalid_url_records_removed": len(invalid_url_rows),
        "invalid_url_source_row_indices": invalid_url_rows,
        "invalid_url_reasons": dict(invalid_url_reasons),
        "class_distribution_after_cleaning": class_distribution,
        "split_strategy": split_strategy,
        "train_group_count": train_group_count,
        "test_group_count": test_group_count,
        "overlapping_group_count": overlapping_group_count,
        "test_size_requested": test_size,
        "random_state": random_state,
        "train_records": int(len(train_frame)),
        "test_records": int(len(test_frame)),
        "train_group_file": train_groups_path.name,
        "test_group_file": test_groups_path.name,
    }
    config_path.write_text(
        json.dumps(config, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    logger.info(
        "Prepared %s URL-only data: %d features, %d train, %d test, "
        "%d invalid URLs removed, split=%s",
        dataset_name,
        len(FEATURE_NAMES),
        len(train_frame),
        len(test_frame),
        len(invalid_url_rows),
        split_strategy,
    )
    return {
        **config,
        "cleaned_path": cleaned_path,
        "train_path": train_path,
        "test_path": test_path,
        "train_groups_path": train_groups_path,
        "test_groups_path": test_groups_path,
        "config_path": config_path,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=sorted(DATASET_SOURCES), default="phiusiil")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    result = preprocess_dataset(
        args.dataset,
        test_size=args.test_size,
        random_state=args.random_state,
    )
    print(
        f"Cleaned {result['cleaned_path']}; train={result['train_records']}, "
        f"test={result['test_records']}; config={result['config_path']}"
    )


if __name__ == "__main__":
    main()
