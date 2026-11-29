"""Strict, local-only validation and parsing for submitted HTTP(S) URLs."""

from __future__ import annotations

import ipaddress
import re
from dataclasses import dataclass
from urllib.parse import SplitResult, urlsplit

import idna

MAX_URL_LENGTH = 8192
MAX_HOSTNAME_LENGTH = 253


class URLValidationError(ValueError):
    """Raised when an input is not a safe, unambiguous absolute HTTP(S) URL."""


@dataclass(frozen=True)
class ValidatedURL:
    original: str
    parts: SplitResult
    hostname: str
    ascii_hostname: str
    port: int | None
    is_ip_address: bool
    has_userinfo: bool


def validate_url(value: str) -> ValidatedURL:
    """Validate URL syntax and normalize its hostname without making network calls."""
    if not isinstance(value, str):
        raise URLValidationError("URL must be provided as text.")
    if not value:
        raise URLValidationError("URL must not be empty.")
    if len(value) > MAX_URL_LENGTH:
        raise URLValidationError(
            f"URL exceeds the maximum allowed length of {MAX_URL_LENGTH} characters."
        )
    if any(character.isspace() or ord(character) < 0x20 or ord(character) == 0x7F
           for character in value):
        raise URLValidationError("URL must not contain whitespace or control characters.")
    if "\\" in value:
        raise URLValidationError("URL must not contain backslashes.")

    try:
        parts = urlsplit(value)
        hostname = parts.hostname
        port = parts.port
    except ValueError as exc:
        raise URLValidationError("URL contains an invalid hostname or port.") from exc

    if parts.scheme.lower() not in {"http", "https"}:
        raise URLValidationError("URL scheme must be http or https.")
    if not parts.netloc or not hostname:
        raise URLValidationError("URL must include a hostname.")
    if parts.netloc.endswith(":"):
        raise URLValidationError("URL must not have an empty port.")
    if port is not None and not 0 <= port <= 65535:
        raise URLValidationError("URL port must be between 0 and 65535.")

    hostname = hostname.lower()
    if hostname.endswith(".."):
        raise URLValidationError("Hostname contains an empty DNS label.")
    if hostname.endswith("."):
        hostname = hostname[:-1]
    if not hostname:
        raise URLValidationError("URL must include a valid hostname.")

    try:
        address = ipaddress.ip_address(hostname)
    except ValueError:
        if "%" in hostname:
            raise URLValidationError("Percent-encoded hostnames are not supported.")
        if hostname.isascii() and not any(
            label.startswith("xn--") for label in hostname.split(".")
        ):
            labels = hostname.split(".")
            if any(
                len(label) > 63
                or not re.fullmatch(
                    r"[a-z0-9](?:[a-z0-9-]*[a-z0-9])?",
                    label,
                )
                for label in labels
            ):
                raise URLValidationError("Hostname contains an invalid DNS label.")
            ascii_hostname = hostname
        else:
            try:
                ascii_hostname = idna.encode(
                    hostname,
                    uts46=True,
                    std3_rules=True,
                ).decode("ascii").lower()
            except idna.IDNAError as exc:
                raise URLValidationError(
                    "Hostname is not a valid internationalized domain name."
                ) from exc
        if len(ascii_hostname) > MAX_HOSTNAME_LENGTH:
            raise URLValidationError("Hostname exceeds the maximum DNS name length.")
        is_ip_address = False
    else:
        ascii_hostname = address.compressed.lower()
        is_ip_address = True

    return ValidatedURL(
        original=value,
        parts=parts,
        hostname=hostname,
        ascii_hostname=ascii_hostname,
        port=port,
        is_ip_address=is_ip_address,
        has_userinfo=parts.username is not None or parts.password is not None,
    )
