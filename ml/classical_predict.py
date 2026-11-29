"""Load schema-checked classical models and predict from URL-only features."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from ml.classical_train import DEFAULT_MODEL_DIR, MODEL_NAMES
from ml.url_features import FEATURE_NAMES, FEATURE_SCHEMA_VERSION, extract_url_features


class ModelCompatibilityError(ValueError):
    """Raised when a saved estimator does not match the current feature schema."""


def validate_model_compatibility(estimator: Any, metadata: dict[str, Any]) -> None:
    """Check schema version, ordered columns, labels, and estimator dimensions."""
    if metadata.get("feature_schema_version") != FEATURE_SCHEMA_VERSION:
        raise ModelCompatibilityError("Model feature schema version is incompatible.")
    if metadata.get("feature_names") != list(FEATURE_NAMES):
        raise ModelCompatibilityError("Model feature columns or their order differ.")
    if metadata.get("label_mapping") != {"0": "phishing", "1": "legitimate"}:
        raise ModelCompatibilityError("Model label mapping is incompatible.")
    if not callable(getattr(estimator, "predict", None)):
        raise ModelCompatibilityError("Saved artifact is not a prediction estimator.")
    feature_count = getattr(estimator, "n_features_in_", None)
    if feature_count is not None and feature_count != len(FEATURE_NAMES):
        raise ModelCompatibilityError(
            f"Model expects {feature_count} features; current schema has "
            f"{len(FEATURE_NAMES)}."
        )
    classes = set(np.asarray(getattr(estimator, "classes_", [])).tolist())
    if classes != {0, 1}:
        raise ModelCompatibilityError("Model must support both classes 0 and 1.")


def load_classical_model(
    model_key: str = "best",
    model_dir: Path = DEFAULT_MODEL_DIR,
) -> tuple[Any, dict[str, Any]]:
    """Load a known model key, validating its metadata before use."""
    model_dir = Path(model_dir)
    if model_key == "best":
        comparison_path = model_dir / "model_comparison.json"
        if not comparison_path.is_file():
            raise FileNotFoundError(
                f"Model comparison is missing at {comparison_path}; train models first."
            )
        comparison = json.loads(comparison_path.read_text(encoding="utf-8"))
        model_key = comparison["selection"]["selected_model_key"]
    if model_key not in MODEL_NAMES:
        raise ValueError(
            f"Unknown model {model_key!r}; choose 'best' or one of "
            f"{', '.join(sorted(MODEL_NAMES))}."
        )

    metadata_path = model_dir / f"{model_key}.json"
    model_path = model_dir / f"{model_key}.joblib"
    if not metadata_path.is_file() or not model_path.is_file():
        raise FileNotFoundError(
            f"Model artifacts for {model_key!r} are incomplete in {model_dir}."
        )
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("model_key") != model_key:
        raise ModelCompatibilityError("Model key does not match its metadata.")
    estimator = joblib.load(model_path)
    validate_model_compatibility(estimator, metadata)
    return estimator, metadata


def predict_url(
    url: str,
    model_key: str = "best",
    model_dir: Path = DEFAULT_MODEL_DIR,
) -> dict[str, Any]:
    """Return a real model prediction and phishing-oriented score for one URL."""
    estimator, metadata = load_classical_model(model_key, model_dir)
    feature_values = extract_url_features(url)
    features = pd.DataFrame(
        [[feature_values[name] for name in FEATURE_NAMES]],
        columns=FEATURE_NAMES,
    )
    prediction = int(estimator.predict(features)[0])
    if prediction not in (0, 1):
        raise ModelCompatibilityError(f"Model returned unsupported class {prediction}.")

    if hasattr(estimator, "predict_proba"):
        classes = list(estimator.classes_)
        score = float(
            estimator.predict_proba(features)[0][classes.index(0)]
        )
        score_type = "probability_of_phishing"
    elif hasattr(estimator, "decision_function"):
        decision = np.asarray(estimator.decision_function(features))
        if decision.ndim != 1:
            raise ModelCompatibilityError("Only binary decision scores are supported.")
        classes = list(estimator.classes_)
        score = float(-decision[0] if classes[1] == 1 else decision[0])
        score_type = "decision_margin_positive_for_phishing"
    else:
        raise ModelCompatibilityError(
            "Model has neither probability nor decision scores."
        )

    return {
        "model_key": metadata["model_key"],
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "predicted_label": prediction,
        "predicted_class": "phishing" if prediction == 0 else "legitimate",
        "score": score,
        "score_type": score_type,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True, help="Absolute HTTP(S) URL to analyze.")
    parser.add_argument(
        "--model",
        choices=["best", *sorted(MODEL_NAMES)],
        default="best",
    )
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    args = parser.parse_args()
    result = predict_url(args.url, model_key=args.model, model_dir=args.model_dir)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
