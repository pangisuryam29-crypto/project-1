"""Extract a stable numeric feature schema from URL text without visiting it."""

from __future__ import annotations

import argparse
from urllib.parse import parse_qsl

from ml.url_validator import ValidatedURL, validate_url

FEATURE_SCHEMA_VERSION = "url-only-v1"
FEATURE_NAMES = (
    "url_length",
    "domain_length",
    "port",
    "port_present",
    "subdomain_count",
    "https_scheme",
    "hostname_is_ip",
    "dot_count",
    "hyphen_count",
    "special_character_count",
    "digit_count",
    "suspicious_pattern_count",
    "path_length",
    "query_parameter_count",
    "hostname_label_count",
    "has_at_symbol",
    "has_double_slash_path",
    "has_punycode_hostname",
    "has_percent_encoding",
    "has_https_token_in_hostname",
    "has_userinfo",
    "has_many_subdomains",
)


def _hostname_features(parsed: ValidatedURL) -> tuple[int, int, int]:
    if parsed.is_ip_address:
        return len(parsed.ascii_hostname), 0, 1
    labels = parsed.ascii_hostname.split(".")
    label_count = len(labels)
    # This URL-only estimate assumes a two-label registrable domain; it does not
    # consult DNS or a public-suffix service.
    return len(parsed.ascii_hostname), max(label_count - 2, 0), label_count


def _suspicious_flags(parsed: ValidatedURL, subdomain_count: int) -> dict[str, int]:
    hostname = parsed.ascii_hostname
    path = parsed.parts.path
    flags = {
        "has_at_symbol": int("@" in parsed.original),
        "has_double_slash_path": int("//" in path),
        "has_punycode_hostname": int(
            any(label.startswith("xn--") for label in hostname.split("."))
        ),
        "has_percent_encoding": int("%" in parsed.original),
        "has_https_token_in_hostname": int(
            "https" in hostname and parsed.parts.scheme.lower() != "https"
        ),
        "has_userinfo": int(parsed.has_userinfo),
        "has_many_subdomains": int(subdomain_count >= 3),
    }
    return flags


def extract_url_features(url: str) -> dict[str, int]:
    """Return all URL-only features in the stable model-training schema order."""
    parsed = validate_url(url)
    domain_length, subdomain_count, label_count = _hostname_features(parsed)
    flags = _suspicious_flags(parsed, subdomain_count)
    query_parameter_count = len(
        parse_qsl(parsed.parts.query, keep_blank_values=True)
    )
    suspicious_pattern_count = sum(flags.values()) + int(parsed.is_ip_address)

    features = {
        "url_length": len(url),
        "domain_length": domain_length,
        "port": parsed.port or 0,
        "port_present": int(parsed.port is not None),
        "subdomain_count": subdomain_count,
        "https_scheme": int(parsed.parts.scheme.lower() == "https"),
        "hostname_is_ip": int(parsed.is_ip_address),
        "dot_count": url.count("."),
        "hyphen_count": url.count("-"),
        "special_character_count": sum(not character.isalnum() for character in url),
        "digit_count": sum(character.isdigit() for character in url),
        "suspicious_pattern_count": suspicious_pattern_count,
        "path_length": len(parsed.parts.path),
        "query_parameter_count": query_parameter_count,
        "hostname_label_count": label_count,
        **flags,
    }
    if tuple(features) != FEATURE_NAMES:
        raise RuntimeError("Extracted URL feature schema does not match FEATURE_NAMES.")
    return features


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        choices=("phiusiil",),
        default="phiusiil",
        help="Create URL-only train/test CSVs from a dataset that includes URLs.",
    )
    args = parser.parse_args()
    from ml.preprocessing import prepare_url_only_training_data

    result = prepare_url_only_training_data(args.dataset)
    print(
        f"URL-only schema {FEATURE_SCHEMA_VERSION}: "
        f"{len(FEATURE_NAMES)} features; "
        f"train={result['train_records']}, test={result['test_records']}; "
        f"invalid_urls_removed={result['invalid_url_records_removed']}; "
        f"files: {result['train_path']}, {result['test_path']}"
    )


if __name__ == "__main__":
    main()
