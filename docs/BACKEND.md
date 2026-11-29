# FastAPI backend

The backend exposes interactive OpenAPI documentation at `/docs` and a JSON
OpenAPI schema at `/openapi.json`. The URL scanning routes use the trained
classical model and use the trained QSVC when its model artifacts are present.
Submitted URLs are never fetched, resolved, or executed.

## Endpoints

| Method | Path | Behavior |
| --- | --- | --- |
| `GET` | `/api/health` | Liveness and SQLite connectivity check |
| `POST` | `/api/scan` | Predict from URL text and save the complete scan result in SQLite |
| `GET` | `/api/history?limit=20&offset=0` | Newest-first scan history; supports `search`, `classification`, and `risk_category` filters before pagination |
| `GET` | `/api/history/{scan_id}` | Retrieve a saved scan |
| `GET` | `/api/dashboard/stats` | Compute counts and risk categories from saved scans |
| `GET` | `/api/models/comparison` | Read persisted classical and quantum evaluation results |
| `GET` | `/api/reports/csv` | Download saved scans as CSV |
| `GET` | `/api/reports/pdf` | Download saved scans, model outputs, explanations, and available evaluation metrics as PDF |
| `POST` | `/api/predict` | Prediction-only endpoint retained for compatibility |
| `POST` | `/api/url-features` | Extract URL features without prediction |

Scan requests reject extra fields, non-string URLs, unsupported URL syntax, and
URLs exceeding 8,192 characters. Trained classical artifacts are required for
scanning; absent quantum artifacts are reported as unavailable. Missing or
incompatible classical models return a service-unavailable error rather than a
fabricated prediction.

## Persistence

Scan history is stored in `database/scan_history.sqlite3` by default. Override
this path with `PHISHING_DATABASE_PATH`. The submitted URL is stored because
history details are requested; restrict access to the database. CSV and PDF
exports show only each URL's origin and omit credentials, paths, query strings,
and fragments. Reports contain database records only. PDF evaluation metrics
come from saved model-comparison files; unavailable metrics are identified as
unavailable rather than fabricated. SQLite tables and indexes are initialized
automatically when a history, scan, stats, or export endpoint first accesses
the repository. Database errors return HTTP 503.

History filtering is applied before pagination. For example:

```text
/api/history?search=example.org&classification=phishing&risk_category=high&limit=20&offset=0
```

## CORS, logging, and rate limits

CORS allows only the configured `FRONTEND_ORIGIN`; it defaults to
`http://127.0.0.1:5500` for a local VS Code Live Server setup. Set this
environment variable to the exact deployed frontend origin. Wildcards, paths,
and credentials are not allowed.

Requests are logged with method, path, status, and elapsed time. URL bodies and
query strings are not logged. Rate limits are per socket peer and per process:
10 `/api/scan` or `/api/predict` requests per minute, and 60 requests per minute
for other `/api` routes. `Retry-After` is returned with HTTP 429 responses.
Forwarded client-IP headers are not trusted, so deployments behind a reverse
proxy should configure proxy handling and a shared rate limiter before
exposing multiple workers publicly.

Example PowerShell configuration:

```powershell
$env:FRONTEND_ORIGIN = "http://127.0.0.1:5500"
$env:PHISHING_DATABASE_PATH = "database/scan_history.sqlite3"
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --reload
```
