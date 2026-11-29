# Development setup

## Requirements

- Python 3.10 or newer
- pip

## Windows PowerShell

Run these commands from the project root:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pytest
python -m uvicorn backend.app.main:app --reload
```

If PowerShell prevents environment activation, either adjust the execution
policy for your user according to your organization's guidance or invoke the
environment executables directly:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --reload
```

## macOS and Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pytest
python -m uvicorn backend.app.main:app --reload
```

The API health check is `http://127.0.0.1:8000/api/health`; API docs are at
`http://127.0.0.1:8000/docs`.

The scan API persists results in SQLite. Set `FRONTEND_ORIGIN` to the exact
browser origin (the local default is `http://127.0.0.1:5500`) and optionally
set `PHISHING_DATABASE_PATH` before starting the server. See
[BACKEND.md](BACKEND.md) for all endpoints, rate limits, CORS, and data handling.

## Dataset collection and preprocessing

From the project root, download the primary dataset, preprocess it, and
generate its report and visualization:

```powershell
python -m ml.dataset_loader --dataset phiusiil
python -m ml.preprocessing --dataset phiusiil
python -m ml.dataset_analysis --dataset phiusiil
```

Replace `phiusiil` with `phishing_websites` to explicitly use the UCI benchmark.
See [DATASETS.md](DATASETS.md) for dataset provenance and output details.

Generate the matching URL-only training split from PhiUSIIL with:

```powershell
.\.venv\Scripts\python.exe -m ml.url_features --dataset phiusiil
```

The feature API is `POST http://127.0.0.1:8000/api/url-features`. See
[URL_FEATURES.md](URL_FEATURES.md) for the schema and validation behavior.
