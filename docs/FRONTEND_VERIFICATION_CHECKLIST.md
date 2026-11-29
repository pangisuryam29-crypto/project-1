# Frontend verification checklist

Verified on 2026-11-29 against the local frontend and FastAPI services.

## Browser checks

- [x] Dashboard loads live SQLite statistics and recent history; its trend SVG
  renders from returned scan records.
- [x] API status shows **API connected**.
- [x] All navigation destinations open: Dashboard, URL Scanner, Detection
  Results, Quantum ML Lab, Model Comparison, Scan History, Reports, and About
  Project.
- [x] The model comparison chart and table render saved evaluation metrics for
  the four classical models and the two small-experiment results.
- [x] History search for an existing URL returned one matching record;
  **Clear** restored the full list.
- [x] Reports page displays the saved-record count and enables CSV/PDF actions
  when records exist. The real API exports are also verified in the isolated
  integration test.
- [x] At a short 482-pixel browser viewport, the final navigation item was
  initially below the fixed sidebar. The sidebar now scrolls vertically, and
  **About Project** opens successfully.
- [x] Empty/error states remain explicit; charts and tables are not populated
  with sample data.

## Automated and integration checks

- [x] `node --check frontend\app.js` passes.
- [x] The backend health endpoint returns `healthy`; the browser dashboard
  reports the API as connected.
- [x] The isolated integration test submits one URL to the real model service,
  persists it in a temporary SQLite database, and verifies history, dashboard
  statistics, comparison data, CSV, and PDF responses.
- [x] History search, pagination/filter API behavior, malformed input, rate
  limiting, CORS, and database/model error responses are covered by pytest.

The browser scan form was not submitted during this check, so the active
history database was not changed by frontend verification. The real scan
integration test uses a temporary database.
