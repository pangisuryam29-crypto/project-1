# Quantum-Assisted Phishing Website Detection Using Machine Learning

The project provides a FastAPI service, UCI dataset collection and
preprocessing, safe URL-only feature extraction, and a leakage-aware classical
machine-learning training and prediction pipeline. Model evaluation reports
are generated from actual training runs; no prediction results are fabricated.

## Technology

- Python, FastAPI, HTML, CSS, and JavaScript
- SQLite
- Scikit-learn
- Qiskit and Qiskit Machine Learning
- ReportLab for persisted-scan PDF reports
- Accessible SVG charts for the live dashboard and model comparisons

## Project layout

```text
backend/                 FastAPI application
  app/
    api/routes/          API routes, including health
    core/                Shared application configuration
database/                Database files and future schema/migrations
docs/                    Setup and project documentation
frontend/                Browser application assets
ml/                      Classical machine-learning and URL feature components
  classical_train.py    Tune and evaluate four classical classifiers
  classical_predict.py  Load a compatible model and classify a URL
  url_features.py       URL-only extraction and training schema
  url_validator.py      Local URL and IDN validation (no URL fetching)
quantum_ml/               Small local Qiskit QSVC experiment
data/raw/                 Downloaded source data and provenance metadata
data/processed/           Cleaned data, splits, reports, and visualizations
tests/                   Automated tests
requirements.txt         Python dependencies
```

## Setup and run

Follow [the setup guide](docs/SETUP.md) to create and activate a virtual
environment, install dependencies, run tests, and start the API.

The health endpoint is available at `GET /api/health`. Interactive API
documentation is available at `/docs` while the server is running.
See the [system test report](docs/SYSTEM_TEST_REPORT.md) and
[frontend verification checklist](docs/FRONTEND_VERIFICATION_CHECKLIST.md) for
the end-to-end checks and their results.

## Collect and prepare UCI phishing datasets

The loader downloads only the specifically selected dataset from its official
UCI ID: PhiUSIIL (ID 967) or the Phishing Websites benchmark (ID 327). It saves
the untouched source CSV and source/license metadata under `data/raw/`. It does
not substitute another dataset if a download fails.

From the project root, run these commands to collect, preprocess, and analyze
PhiUSIIL:

```powershell
python -m ml.dataset_loader --dataset phiusiil
python -m ml.preprocessing --dataset phiusiil
python -m ml.dataset_analysis --dataset phiusiil
```

For the optional benchmark, run the same commands with
`--dataset phishing_websites`. See [Dataset guide](docs/DATASETS.md) for source
details, generated files, split behavior, and Windows commands using `.venv`.

## Extract URL-only features

The runtime extractor and backend endpoint share the versioned `url-only-v1`
schema. Create matching PhiUSIIL training files with:

```powershell
python -m ml.url_features --dataset phiusiil
```

The extractor parses URL text locally; it does not resolve, fetch, or execute
the submitted URL. Existing full UCI model tables contain page-derived features
and are not compatible with this URL-only schema. See the
[URL feature guide](docs/URL_FEATURES.md).

## Train and use classical models

Generate the URL-only training data and domain-group sidecars, then train and
evaluate Logistic Regression, Decision Tree, Random Forest, and linear SVM:

```powershell
python -m ml.url_features --dataset phiusiil
python -m ml.classical_train
```

Training tunes hyperparameters with three-fold stratified, domain-grouped
cross-validation on the training partition. The held-out test partition is
used only for final evaluation. Models, metadata, metrics, confusion matrices,
ROC curves, and the CV-based comparison report are written to
`models/classical/`. To classify a URL using the selected saved model:

```powershell
python -m ml.classical_predict --url "https://example.com"
```

On the current PhiUSIIL URL-only split (189,063 training / 46,731 test
records), Random Forest was selected by training-CV phishing ROC-AUC (0.9975).
Its held-out results were accuracy 0.9964, phishing precision 0.9992, recall
0.9922, F1 0.9957, and ROC-AUC 0.9983. These are dataset-specific results,
not a guarantee of real-world performance. A smoke prediction classified
`https://www.wikipedia.org/` as phishing, illustrating that URL-only models
can make false-positive predictions; treat scores as screening signals, not
proof of a site's legitimacy or maliciousness. See
[`models/classical/model_comparison.md`](models/classical/model_comparison.md)
for all four models' results.

## Run the small quantum experiment

After generating the URL-only PhiUSIIL split, run the local simulator-based
quantum-kernel experiment and its classical RBF-SVC baseline:

```powershell
python -m quantum_ml.quantum_train
python -m quantum_ml.quantum_predict --url "https://example.com"
```

It uses a deterministic 32-per-class sample from the existing domain-disjoint
partitions, four selected features, `FidelityQuantumKernel`, and `QSVC`. Results
and timing are saved under `models/quantum/`. This small simulation is for
reproducibility and comparison; it does not demonstrate quantum advantage.
See the [quantum experiment guide](docs/QUANTUM_ML.md).

## Scan and explain a URL

With the classical model trained, submit a URL to `POST /api/predict`:

```powershell
Invoke-RestMethod -Method Post `
  -Uri http://127.0.0.1:8000/api/predict `
  -ContentType "application/json" `
  -Body '{"url":"https://example.com"}'
```

The endpoint returns both available model predictions, an explicit uncertain
classification on disagreement, deterministic URL risk rules, relevant URL
features, model versions, and a UTC timestamp. It does not fetch the URL.
Confidence is `null` because the saved models have no validated calibration;
the risk score is a documented rule tally, not a probability. See the
[prediction and explanation guide](docs/PREDICTION.md).

## FastAPI backend

The backend also exposes searchable, filterable, paginated scan history,
dashboard statistics, model comparisons, and CSV/PDF reports. Reports use
actual SQLite records and saved evaluation metrics; URL credentials, paths,
query strings, and fragments are omitted from exports. Scan history is stored
in SQLite at `database/scan_history.sqlite3` by default. CORS is restricted to
the configured `FRONTEND_ORIGIN`; request logging excludes URL bodies, and
per-process rate limits protect scan and API routes. See the
[backend guide](docs/BACKEND.md) for endpoint details, database configuration,
and limits.

## Serve the frontend dashboard

With FastAPI running and `FRONTEND_ORIGIN` set to the frontend origin, serve the
static dashboard from the project root:

```powershell
.\.venv\Scripts\python.exe -m http.server 5500 --bind 127.0.0.1 --directory frontend
```

Open `http://127.0.0.1:5500`. The dashboard fetches live scan history,
statistics, comparison metrics, and CSV/PDF reports from FastAPI. See the
[frontend guide](docs/FRONTEND.md) for configuration and behavior.
