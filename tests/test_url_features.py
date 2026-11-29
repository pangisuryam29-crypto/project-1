import json
import socket
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend.app.main import app
from ml.preprocessing import (
    DatasetValidationError,
    prepare_url_only_training_data,
)
from ml.url_features import (
    FEATURE_NAMES,
    FEATURE_SCHEMA_VERSION,
    extract_url_features,
)
from ml.url_validator import URLValidationError, validate_url

client = TestClient(app)


def test_extractor_returns_exact_numeric_schema_for_regular_url() -> None:
    url = "https://shop.example.com/account/view?id=4&next=%2Fhome"

    features = extract_url_features(url)

    assert tuple(features) == FEATURE_NAMES
    assert all(type(value) is int for value in features.values())
    assert features["url_length"] == len(url)
    assert features["domain_length"] == len("shop.example.com")
    assert features["port"] == 0
    assert features["port_present"] == 0
    assert features["subdomain_count"] == 1
    assert features["https_scheme"] == 1
    assert features["hostname_is_ip"] == 0
    assert features["query_parameter_count"] == 2
    assert features["has_percent_encoding"] == 1


def test_ip_host_and_ipv6_are_parsed_without_network_access(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def deny_connection(*args: object, **kwargs: object) -> None:
        raise AssertionError("URL feature extraction must not open a network connection")

    monkeypatch.setattr(socket.socket, "connect", deny_connection)
    ipv4_features = extract_url_features("http://192.0.2.1:8080/a")
    ipv6 = validate_url("https://[2001:db8::1]/")

    assert ipv4_features["hostname_is_ip"] == 1
    assert ipv4_features["port"] == 8080
    assert ipv4_features["port_present"] == 1
    assert ipv4_features["https_scheme"] == 0
    assert ipv6.is_ip_address is True
    assert ipv6.ascii_hostname == "2001:db8::1"


def test_internationalized_hostname_is_normalized_to_idna() -> None:
    parsed = validate_url("https://例え.テスト/道")
    features = extract_url_features("https://例え.テスト/道")

    assert parsed.ascii_hostname.startswith("xn--")
    assert features["has_punycode_hostname"] == 1
    assert features["domain_length"] == len(parsed.ascii_hostname)


def test_ascii_hostname_with_non_idna_reserved_hyphen_pattern_is_accepted() -> None:
    parsed = validate_url("https://cs--33129-view-mail-ups.firebaseapp.com/")

    assert parsed.ascii_hostname == "cs--33129-view-mail-ups.firebaseapp.com"


@pytest.mark.parametrize(
    "url",
    [
        "",
        "example.com/path",
        "ftp://example.com/file",
        "https:///missing-host",
        "https://example.com:invalid/",
        "https://example.com:/",
        "https://[2001:db8::1/",
        "https://example.com../",
        "https://example.com/path with spaces",
        "https://example.com\\@evil.test/",
        "https://exa_mple.com/",
        "https://☃.example/",
    ],
)
def test_malformed_or_unsupported_urls_are_rejected(url: str) -> None:
    with pytest.raises(URLValidationError):
        validate_url(url)


def test_suspicious_url_indicators_are_features_not_a_verdict() -> None:
    url = "http://trusted.example@evil.test//signin?next=https://trusted.example"

    features = extract_url_features(url)

    assert features["has_at_symbol"] == 1
    assert features["has_userinfo"] == 1
    assert features["has_double_slash_path"] == 1
    assert features["https_scheme"] == 0
    assert features["suspicious_pattern_count"] >= 3
    assert "prediction" not in features


def test_feature_count_and_maximum_length_are_enforced() -> None:
    with pytest.raises(URLValidationError, match="maximum allowed length"):
        validate_url("https://example.com/" + "a" * 8192)
    assert len(FEATURE_NAMES) == 22
    assert FEATURE_SCHEMA_VERSION == "url-only-v1"


def test_backend_endpoint_returns_the_same_feature_schema() -> None:
    response = client.post(
        "/api/url-features",
        json={"url": "https://example.org/login?continue=%2F"},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["feature_schema_version"] == FEATURE_SCHEMA_VERSION
    assert body["feature_names"] == list(FEATURE_NAMES)
    assert tuple(body["features"]) == FEATURE_NAMES
    assert "url" not in body


def test_backend_endpoint_rejects_bad_urls_and_extra_fields() -> None:
    invalid_url = client.post("/api/url-features", json={"url": "javascript:alert(1)"})
    extra_field = client.post(
        "/api/url-features",
        json={"url": "https://example.com", "fetch": True},
    )

    assert invalid_url.status_code == 422
    assert extra_field.status_code == 422


def test_url_only_training_data_uses_runtime_feature_schema(tmp_path: Path) -> None:
    rows = []
    for domain_number in range(20):
        label = domain_number % 2
        rows.append(
            {
                "URL": f"https://site{domain_number}.example/login?q={domain_number}",
                "Domain": f"site{domain_number}.example",
                "label": label,
            }
        )
    raw_path = tmp_path / "phiusiil.csv"
    pd.DataFrame(rows).to_csv(raw_path, index=False)
    processed_dir = tmp_path / "processed"

    result = prepare_url_only_training_data(
        "phiusiil",
        raw_csv_path=raw_path,
        processed_dir=processed_dir,
    )
    train = pd.read_csv(result["train_path"])
    test = pd.read_csv(result["test_path"])
    train_groups = pd.read_csv(result["train_groups_path"])
    test_groups = pd.read_csv(result["test_groups_path"])
    expected_columns = [*FEATURE_NAMES, "label"]

    assert train.columns.tolist() == expected_columns
    assert test.columns.tolist() == expected_columns
    assert result["feature_schema_version"] == FEATURE_SCHEMA_VERSION
    assert result["overlapping_group_count"] == 0
    assert len(train_groups) == len(train)
    assert len(test_groups) == len(test)
    assert set(train_groups["group_id"]).isdisjoint(test_groups["group_id"])
    assert json.loads(result["config_path"].read_text(encoding="utf-8"))[
        "feature_columns"
    ] == list(FEATURE_NAMES)
    assert Path(result["cleaned_path"]).exists()


def test_url_only_training_reports_and_skips_malformed_source_rows(
    tmp_path: Path,
) -> None:
    rows = [
        {
            "URL": (
                "https://☃.invalid/" if domain_number == 7
                else f"https://site{domain_number}.example/"
            ),
            "Domain": f"site{domain_number}.example",
            "label": domain_number % 2,
        }
        for domain_number in range(20)
    ]
    raw_path = tmp_path / "phiusiil.csv"
    pd.DataFrame(rows).to_csv(raw_path, index=False)

    result = prepare_url_only_training_data(
        "phiusiil",
        raw_csv_path=raw_path,
        processed_dir=tmp_path / "processed",
    )

    assert result["invalid_url_records_removed"] == 1
    assert result["invalid_url_source_row_indices"] == [7]
    assert result["train_records"] + result["test_records"] == 19
    assert result["overlapping_group_count"] == 0


def test_dataset_without_url_column_cannot_build_url_training_data(
    tmp_path: Path,
) -> None:
    raw_path = tmp_path / "benchmark.csv"
    pd.DataFrame({"Result": [-1, 1], "feature": [0, 1]}).to_csv(
        raw_path,
        index=False,
    )

    with pytest.raises(DatasetValidationError, match="URL column"):
        prepare_url_only_training_data(
            "phishing_websites",
            raw_csv_path=raw_path,
            processed_dir=tmp_path / "processed",
        )
