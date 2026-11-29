"""Load the saved quantum kernel model and predict from a URL."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from ml.url_features import extract_url_features
from quantum_ml.quantum_config import (
    DEFAULT_MODEL_DIR,
    FEATURE_SCHEMA_VERSION,
    QUANTUM_FEATURE_NAMES,
    QUANTUM_MODEL_SCHEMA_VERSION,
    validate_quantum_environment,
)
from quantum_ml.quantum_features import transform_quantum_features


class QuantumModelCompatibilityError(ValueError):
    """Raised when persisted quantum artifacts do not match this feature schema."""


def load_quantum_model(
    model_dir: Path = DEFAULT_MODEL_DIR,
) -> tuple[Any, Any, dict[str, Any]]:
    """Load a persisted QSVC and scaler after validating their metadata."""
    validate_quantum_environment()
    model_dir = Path(model_dir)
    metadata_path = model_dir / "qsvc.json"
    model_path = model_dir / "qsvc.joblib"
    if not metadata_path.is_file() or not model_path.is_file():
        raise FileNotFoundError(
            f"Quantum model artifacts are incomplete in {model_dir}; "
            "run `python -m quantum_ml.quantum_train` first."
        )
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("model_schema_version") != QUANTUM_MODEL_SCHEMA_VERSION:
        raise QuantumModelCompatibilityError("Quantum model schema version differs.")
    if metadata.get("feature_schema_version") != FEATURE_SCHEMA_VERSION:
        raise QuantumModelCompatibilityError("URL feature schema version differs.")
    if metadata.get("feature_names") != list(QUANTUM_FEATURE_NAMES):
        raise QuantumModelCompatibilityError("Quantum feature names or order differ.")
    if metadata.get("label_mapping") != {"0": "phishing", "1": "legitimate"}:
        raise QuantumModelCompatibilityError("Quantum model label mapping differs.")

    bundle = joblib.load(model_path)
    if not isinstance(bundle, dict) or set(bundle) != {"model", "scaler"}:
        raise QuantumModelCompatibilityError("Quantum artifact bundle is malformed.")
    estimator = bundle["model"]
    scaler = bundle["scaler"]
    if not callable(getattr(estimator, "decision_function", None)):
        raise QuantumModelCompatibilityError("Saved QSVC has no decision function.")
    if set(np.asarray(getattr(estimator, "classes_", [])).tolist()) != {0, 1}:
        raise QuantumModelCompatibilityError("Saved QSVC must support labels 0 and 1.")
    if getattr(scaler, "n_features_in_", None) != len(QUANTUM_FEATURE_NAMES):
        raise QuantumModelCompatibilityError("Saved scaler does not match the feature set.")
    return estimator, scaler, metadata


def predict_url(
    url: str,
    model_dir: Path = DEFAULT_MODEL_DIR,
) -> dict[str, Any]:
    """Return a QSVC class and uncalibrated phishing-positive decision margin."""
    estimator, scaler, metadata = load_quantum_model(model_dir)
    values = extract_url_features(url)
    row = pd.DataFrame([values])
    angles = transform_quantum_features(row, scaler)
    classes = np.asarray(estimator.classes_)
    margin = float(np.asarray(estimator.decision_function(angles))[0])
    predicted_label = int(classes[1] if margin > 0 else classes[0])
    phishing_margin = -margin if classes[1] == 1 else margin
    return {
        "model": "QSVC (ZZ fidelity kernel)",
        "model_schema_version": metadata["model_schema_version"],
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "predicted_label": predicted_label,
        "predicted_class": "phishing" if predicted_label == 0 else "legitimate",
        "score": float(phishing_margin),
        "score_type": "decision_margin_positive_for_phishing_not_probability",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True, help="Absolute HTTP(S) URL to analyze.")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    args = parser.parse_args()
    print(json.dumps(predict_url(args.url, args.model_dir), indent=2))


if __name__ == "__main__":
    main()
