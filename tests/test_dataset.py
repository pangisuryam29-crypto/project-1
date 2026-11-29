import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from ml import dataset_loader
from ml.dataset_analysis import generate_dataset_report, inspect_dataframe
from ml.preprocessing import (
    DatasetValidationError,
    normalize_labels,
    preprocess_dataset,
)


def _synthetic_phiusiil_frame() -> pd.DataFrame:
    rows = []
    for domain_number in range(20):
        label = domain_number % 2
        for page_number in range(2):
            rows.append(
                {
                    "FILENAME": f"file-{domain_number}-{page_number}",
                    "URL": f"https://site{domain_number}.example/page{page_number}",
                    "Domain": f"site{domain_number}.example",
                    "TLD": "com" if domain_number % 3 else "org",
                    "URLLength": 30 + page_number,
                    "label": label,
                }
            )
    return pd.DataFrame(rows)


def test_normalize_labels_uses_official_dataset_semantics() -> None:
    assert normalize_labels(
        pd.Series([0, 1, "0", "1"]), "phiusiil"
    ).tolist() == [0, 1, 0, 1]
    assert normalize_labels(
        pd.Series([-1, 1]), "phishing_websites"
    ).tolist() == [0, 1]


def test_normalize_labels_rejects_unrecognized_classes() -> None:
    with pytest.raises(DatasetValidationError, match="Unsupported label"):
        normalize_labels(pd.Series([0, 2]), "phiusiil")


def test_preprocessing_keeps_domains_separate_and_excludes_identifiers(
    tmp_path: Path,
) -> None:
    raw = _synthetic_phiusiil_frame()
    raw.loc[0, "URLLength"] = None
    raw = pd.concat([raw, raw.iloc[[1]]], ignore_index=True)
    raw_path = tmp_path / "phiusiil.csv"
    raw.to_csv(raw_path, index=False)
    output_dir = tmp_path / "processed"

    result = preprocess_dataset(
        "phiusiil",
        raw_csv_path=raw_path,
        processed_dir=output_dir,
        random_state=7,
    )

    train = pd.read_csv(result["train_path"])
    test = pd.read_csv(result["test_path"])
    assert "Domain" not in train.columns
    assert "URL" not in train.columns
    assert "label" in train.columns and "label" in test.columns
    assert train.columns.tolist() == test.columns.tolist()
    assert set(train["label"]) == {0, 1}
    assert set(test["label"]) == {0, 1}
    assert result["exact_duplicates_detected"] == 1
    assert result["duplicates_removed"] == 0
    assert result["duplicate_feature_records"] > 0
    assert result["split_strategy"] == "group_shuffle_split:Domain"
    assert result["feature_count"] == len(train.columns) - 1
    assert result["overlapping_group_count"] == 0
    assert result["train_group_count"] + result["test_group_count"] == 20
    assert json.loads(result["config_path"].read_text(encoding="utf-8"))[
        "random_state"
    ] == 7

    source = raw.drop_duplicates().reset_index(drop=True)
    group_split = result["split_strategy"]
    assert group_split.startswith("group_shuffle_split:")
    assert source["Domain"].nunique() == 20


def test_non_domain_benchmark_uses_stratified_split(tmp_path: Path) -> None:
    rows = [
        {"feature_a": index, "feature_b": index % 3, "Result": 1 if index % 2 else -1}
        for index in range(30)
    ]
    raw_path = tmp_path / "benchmark.csv"
    pd.DataFrame(rows).to_csv(raw_path, index=False)

    result = preprocess_dataset(
        "phishing_websites",
        raw_csv_path=raw_path,
        processed_dir=tmp_path / "processed",
    )

    assert result["split_strategy"] == "stratified_random_split:no_domain_available"
    assert result["class_distribution_after_cleaning"] == {
        "phishing": 15,
        "legitimate": 15,
    }
    assert "Result" not in pd.read_csv(result["train_path"]).columns


def test_repeated_features_without_domains_stay_in_one_split(tmp_path: Path) -> None:
    rows = [
        {
            "feature_a": group,
            "feature_b": group % 3,
            "Result": 1 if group % 2 else -1,
        }
        for group in range(20)
        for _ in range(2)
    ]
    raw_path = tmp_path / "repeated_benchmark.csv"
    pd.DataFrame(rows).to_csv(raw_path, index=False)

    result = preprocess_dataset(
        "phishing_websites",
        raw_csv_path=raw_path,
        processed_dir=tmp_path / "processed",
    )

    train = pd.read_csv(result["train_path"])
    test = pd.read_csv(result["test_path"])
    train_features = set(map(tuple, train.drop(columns="label").to_numpy()))
    test_features = set(map(tuple, test.drop(columns="label").to_numpy()))
    assert result["split_strategy"] == (
        "stratified_group_split:identical_feature_vectors"
    )
    assert result["exact_duplicates_detected"] == 20
    assert result["duplicates_removed"] == 0
    assert result["overlapping_group_count"] == 0
    assert train_features.isdisjoint(test_features)
    assert len(pd.read_csv(result["cleaned_path"])) == len(rows)


def test_loader_fetches_only_requested_uci_id_and_writes_provenance(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    frame = pd.DataFrame(
        {"URL": ["https://a.example", "https://b.example"], "label": [0, 1]}
    )
    fetched = SimpleNamespace(
        data=SimpleNamespace(
            original=frame,
            targets=frame[["label"]],
            ids=None,
            features=frame[["URL"]],
        ),
        metadata=SimpleNamespace(target_col=["label"]),
    )
    requested_ids: list[int] = []

    def fake_fetch(uci_id: int) -> SimpleNamespace:
        requested_ids.append(uci_id)
        return fetched

    monkeypatch.setattr(dataset_loader, "fetch_uci_dataset", fake_fetch)
    raw_path, metadata_path = dataset_loader.download_dataset("phiusiil", tmp_path)

    assert requested_ids == [967]
    assert pd.read_csv(raw_path).equals(frame)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert metadata["record_count"] == 2
    assert metadata["source_label_distribution"] == {"0": 1, "1": 1}
    assert metadata["license"].startswith("Creative Commons Attribution")
    assert metadata["repository_url"] == dataset_loader.DATASET_SOURCES[
        "phiusiil"
    ].repository_url


def test_download_failure_is_reported_without_fallback(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    requested_ids: list[int] = []

    def failed_fetch(uci_id: int) -> None:
        requested_ids.append(uci_id)
        raise OSError("network unavailable")

    monkeypatch.setattr(dataset_loader, "fetch_uci_dataset", failed_fetch)
    with pytest.raises(dataset_loader.DatasetDownloadError, match="network unavailable"):
        dataset_loader.download_dataset("phiusiil", tmp_path)
    assert requested_ids == [967]
    assert list(tmp_path.iterdir()) == []


def test_dataset_analysis_reports_missingness_and_source_distribution(
    tmp_path: Path,
) -> None:
    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"
    raw_dir.mkdir()
    frame = pd.DataFrame(
        {"feature": [1, None, 3], "label": [0, 1, 1]}
    )
    frame.to_csv(raw_dir / "phiusiil.csv", index=False)
    source = dataset_loader.DATASET_SOURCES["phiusiil"]
    (raw_dir / "phiusiil_source.json").write_text(
        json.dumps(
            {
                "dataset_key": "phiusiil",
                "name": source.name,
                "uci_id": source.uci_id,
                "repository_url": source.repository_url,
                "license": source.license,
                "license_url": source.license_url,
                "citation": source.citation,
                "target_column": "label",
            }
        ),
        encoding="utf-8",
    )

    stats = inspect_dataframe(frame, "label")
    assert stats["record_count"] == 3
    assert stats["missing_values"]["feature"] == 1
    report = generate_dataset_report(
        "phiusiil",
        raw_dir=raw_dir,
        processed_dir=processed_dir,
    )
    assert report["class_distribution"] == {"phishing": 1, "legitimate": 2}
    assert report["cleaned_class_distribution"] is None
    assert Path(report["report_markdown"]).is_file()
    assert Path(report["visualization"]).is_file()
