# Step 10: system integration and test report

**Run date:** 2026-11-29  
**Environment:** Windows, Python 3.14.7, local Qiskit simulator  
**Result:** Pass, with one upstream Starlette/httpx deprecation warning.

## Verification results

| Area | Verification | Result |
| --- | --- | --- |
| Dataset loading and provenance | Existing UCI raw CSVs and source metadata are present. The real URL-only train/test tables and group sidecars load and pass schema, label, and group-disjoint checks in the classical and quantum training paths. Dataset tests cover explicit UCI IDs, labels, preprocessing, and download failures without fallback. | Pass |
| URL preprocessing and features | URL-only model data uses the versioned 22-feature schema. The model-data loader rejects column, label, finite-value, and group-sidecar mismatches. URL validation and extraction unit tests pass. | Pass |
| Classical training and loading | An isolated smoke run trained all four classifiers on 1,221 rows selected from the real grouped training partition, evaluated on 12 rows, and loaded/predicted with the selected artifact. No train/test group overlap was observed. | Pass |
| Full classical evaluation | Existing saved evaluation results are read by the API and frontend. The saved Random Forest result is accuracy 0.9964 and phishing ROC-AUC 0.9983 on the documented held-out dataset split; this is a reported dataset result, not a guarantee of real-world performance. | Pass |
| Quantum training and prediction | A fresh isolated QSVC run used 64 training and 64 test records, then reloaded the saved artifact and predicted a URL. Environment: Qiskit 2.6.2 and Qiskit Machine Learning 0.9.1. QSVC accuracy was 0.8594 and phishing ROC-AUC 0.8701; the RBF-SVC baseline accuracy was 0.8594 and ROC-AUC 0.9727. No quantum advantage is claimed. | Pass |
| Model loading and prediction | Real classical and quantum artifacts loaded and made predictions. Prediction output preserves the feature schema and does not claim calibrated confidence. | Pass |
| FastAPI and SQLite integration | A real-model `POST /api/scan` was run with a temporary SQLite database. The test read the saved result through detail/history, dashboard statistics, model comparison, CSV, and PDF endpoints. | Pass |
| Reports and privacy | CSV/PDF responses were generated from the isolated persisted scan. URL paths are redacted; the PDF signature and content type are valid. Existing tests also verify credentials, paths, query strings, and fragments are not exported. | Pass |
| Input and error handling | Pytest covers malformed/extra/oversized scan requests, invalid history filters, 429 rate limiting, CORS restrictions, missing models, and database failures returning 503. | Pass |
| Frontend/backend and charts | Browser reports API connected; all eight navigation destinations opened. Live history search and clear worked. Dashboard trend and model comparison SVG charts rendered from API/database and saved evaluation data. | Pass |
| Frontend syntax | `node --check frontend\app.js` | Pass |

### Automated suite

```text
62 passed, 1 warning in 13.49s
```

The warning is emitted by the installed Starlette TestClient integration:
using `httpx` with `starlette.testclient` is deprecated and Starlette recommends
`httpx2`. It does not fail tests. Dependency changes were not made because this
is an upstream compatibility warning, not a project failure.

## Scope and limitations

- The full 189,063/46,731-record classical training run was not repeated; it
  would overwrite existing model/evaluation artifacts and is not needed to
  verify the checked-in training path. The smaller isolated smoke run exercised
  fitting, grouped CV, persistence, reload, and prediction. Full-scale metrics
  above come from the existing saved evaluation report.
- Dataset downloads were not repeated. The project already has the named UCI
  raw datasets and provenance metadata; dataset download behavior is covered by
  tests without making an external request.
- The fresh quantum run was deliberately small and simulator-based. Its
  measured compute cost and limited sample size do not establish quantum
  advantage.
- The live URL scan test used a temporary database. The target URL was parsed
  locally and never visited.

## Reproduce tests

From the project root in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
node --check frontend\app.js
```

Run the real-model integration check independently:

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests\test_system_integration.py
```

It uses saved trained model artifacts when available and skips with a clear
reason when classical artifacts have not yet been trained.

## Launch the application

In the first PowerShell terminal:

```powershell
$env:FRONTEND_ORIGIN = "http://127.0.0.1:5500"
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --reload --host 127.0.0.1 --port 8000
```

In a second terminal:

```powershell
.\.venv\Scripts\python.exe -m http.server 5500 --bind 127.0.0.1 --directory frontend
```

Open `http://127.0.0.1:5500`; API health is at
`http://127.0.0.1:8000/api/health`.

To regenerate models after explicitly collecting/preparing the named UCI data:

```powershell
.\.venv\Scripts\python.exe -m ml.dataset_loader --dataset phiusiil
.\.venv\Scripts\python.exe -m ml.url_features --dataset phiusiil
.\.venv\Scripts\python.exe -m ml.classical_train
.\.venv\Scripts\python.exe -m quantum_ml.quantum_train
```

The dataset download requires network access to the named UCI repository.
