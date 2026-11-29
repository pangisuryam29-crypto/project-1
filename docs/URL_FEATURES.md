# URL-only feature extraction

## What this module does

`ml.url_validator` validates an absolute HTTP(S) URL and normalizes its hostname
without making DNS or HTTP requests. `ml.url_features` returns a stable ordered
numeric vector (`url-only-v1`) from URL text alone. It never visits the website,
executes scripts, or returns a phishing/legitimate verdict.

The existing UCI processed training tables are not compatible with this
contract: PhiUSIIL includes page-derived fields and the Phishing Websites
benchmark has no URL column. Use the PhiUSIIL URL-only training files generated
by the command below when training a model that consumes these features. Do not
fill unavailable page features with guessed values.

## Feature schema

`FEATURE_NAMES` in `ml/url_features.py` defines the canonical order:

```text
url_length, domain_length, port, port_present, subdomain_count, https_scheme,
hostname_is_ip,
dot_count, hyphen_count, special_character_count, digit_count,
suspicious_pattern_count, path_length, query_parameter_count,
hostname_label_count, has_at_symbol, has_double_slash_path,
has_punycode_hostname, has_percent_encoding, has_https_token_in_hostname,
has_userinfo, has_many_subdomains
```

All values are integers. URL character counts use the original URL text.
`port` is zero when no explicit port is present; `port_present` distinguishes
that from an explicit port. `domain_length` uses the ASCII hostname (IDNA for
internationalized names).
`subdomain_count` is a local estimate (`hostname label count - 2`, minimum
zero); it does not use a public-suffix or network lookup. Query parameters are
counted with blank values included. `suspicious_pattern_count` counts the
individual suspicious indicators plus an IP-literal hostname. These are
features, not a verdict. In particular, `https_scheme=1` is not evidence that
a website is legitimate.
`special_character_count` counts non-alphanumeric characters across the full
URL, and `has_many_subdomains` is set for three or more estimated subdomains.

Valid Unicode IDNs are normalized with UTS #46/STD3 IDNA rules. ASCII hostnames
are checked against DNS label length and LDH syntax; malformed Unicode and
invalid A-labels are rejected. URLs containing whitespace, controls,
backslashes, unsupported schemes, invalid ports, missing hosts, or more than
8,192 characters are rejected.

## Generate matching training data

After downloading the official PhiUSIIL dataset, run from the project root:

```powershell
.\.venv\Scripts\python.exe -m ml.url_features --dataset phiusiil
```

This writes URL-only cleaned, train, and test CSVs and a preprocessing JSON
under `data/processed/`. Their feature columns are exactly `FEATURE_NAMES`,
followed by `label`. Domain-aware splitting prevents a domain from appearing in
both sets. Rows with missing target/URL or invalid URL syntax are excluded and
reported in the preprocessing JSON; the source CSV remains unchanged. Invalid
URL records are reported by zero-based source row index and reason, never by
copying the URL into logs.

The UCI Phishing Websites dataset cannot be used for this URL-only training
schema because it does not contain URL strings.

## Backend API

Start the API as described in [SETUP.md](SETUP.md), then send a JSON POST to
`/api/url-features`:

```json
{"url": "https://shop.example.com/account?id=4"}
```

The response contains `feature_schema_version`, the ordered `feature_names`,
and the numeric `features`. The input URL is not echoed in the response.
Malformed URLs and unsupported schemes receive HTTP 422 responses. No submitted
URL is fetched or executed.
