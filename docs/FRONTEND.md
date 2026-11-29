# Frontend dashboard

The static dashboard in `frontend/` uses vanilla HTML, CSS, and JavaScript; it
has no build step or external runtime dependencies. Its charts and tables are
rendered only from persisted scan history or saved model-evaluation reports.
Empty, unavailable, and error states are shown explicitly rather than filled
with sample data.

See the [frontend verification checklist](FRONTEND_VERIFICATION_CHECKLIST.md)
for the verified pages, charts, history filters, and responsive navigation.

## Run locally

Start FastAPI with the CORS origin matching the frontend server:

```powershell
$env:FRONTEND_ORIGIN = "http://127.0.0.1:5500"
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --reload
```

In another PowerShell terminal, serve the frontend directory:

```powershell
.\.venv\Scripts\python.exe -m http.server 5500 --bind 127.0.0.1 --directory frontend
```

Open `http://127.0.0.1:5500`. The API base defaults to
`http://127.0.0.1:8000`; change the `api-base` meta value in `frontend/index.html`
or define `window.PHISHING_API_BASE` before `app.js` when using a different API
origin. The API server must allow the exact browser origin through
`FRONTEND_ORIGIN`.

The scanner persists through `POST /api/scan`; model comparison, dashboard
statistics, history, and CSV export use their respective FastAPI endpoints.
The trend chart summarizes the records loaded from the most recent history
page; it is not a full-database time-series endpoint.

## Frontend behavior

- Navigation switches between dashboard, scanner, detection results, quantum
  lab, model comparison, history, reports, and project information.
- A scan displays real model output and navigates to its result details.
- History search and classification/risk filters run against SQLite before
  pagination; detail buttons reopen the saved prediction.
- CSV and PDF downloads use the backend report endpoints. Exports omit URL
  credentials, paths, query strings, and fragments.
- The PDF includes saved scan results and explanations plus available metrics
  from the model evaluation reports; missing evaluation data is not invented.
- Chart and list empty states mean the backend returned no records or reports;
  network and API failures are displayed as errors.
- All API-provided text, including submitted URLs, is inserted as text rather
  than interpreted as HTML.
