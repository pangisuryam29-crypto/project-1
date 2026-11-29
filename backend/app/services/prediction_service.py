"""Local-only phishing prediction and transparent URL risk explanation."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from ml.classical_predict import DEFAULT_MODEL_DIR as DEFAULT_CLASSICAL_MODEL_DIR
from ml.classical_predict import load_classical_model
from ml.url_features import FEATURE_NAMES, FEATURE_SCHEMA_VERSION, extract_url_features
from quantum_ml.quantum_config import DEFAULT_MODEL_DIR as DEFAULT_QUANTUM_MODEL_DIR
from quantum_ml.quantum_features import transform_quantum_features
from quantum_ml.quantum_predict import load_quantum_model

ModelClass = Literal["phishing", "legitimate"]
Classification = Literal["phishing", "legitimate", "uncertain"]


def _risk_indicator(features: dict[str, int]) -> dict[str, Any]:
    """Apply fixed, documented URL indicators; HTTPS never subtracts risk."""
    rules = (
        ("ip_hostname", bool(features["hostname_is_ip"]), 25,
         "The hostname is an IP address rather than a DNS name."),
        ("userinfo", bool(features["has_userinfo"]), 25,
         "The URL embeds username or password information before the hostname."),
        ("https_token_in_hostname", bool(features["has_https_token_in_hostname"]), 20,
         "The hostname contains an HTTPS-like token while the URL is not HTTPS."),
        ("punycode_hostname", bool(features["has_punycode_hostname"]), 15,
         "The hostname contains an IDN Punycode label."),
        ("many_subdomains", bool(features["has_many_subdomains"]), 15,
         "The hostname has three or more estimated subdomains."),
        ("double_slash_in_path", bool(features["has_double_slash_path"]), 10,
         "The URL path contains a repeated slash."),
        ("long_url", features["url_length"] >= 100, 10,
         "The URL is at least 100 characters long."),
        ("non_https_scheme", not bool(features["https_scheme"]), 10,
         "The URL does not use HTTPS; this is only a weak risk signal."),
    )
    triggered = [
        {"rule": key, "points": points, "description": description}
        for key, matched, points, description in rules
        if matched
    ]
    score = min(100, sum(item["points"] for item in triggered))
    if score >= 50:
        category = "high"
    elif score >= 20:
        category = "moderate"
    else:
        category = "low"
    return {
        "score": score,
        "maximum": 100,
        "category": category,
        "rules_triggered": triggered,
        "method": "fixed additive URL indicators; not a calibrated probability",
    }


def _prediction_name(value: Any, model_name: str) -> ModelClass:
    prediction = int(value)
    if prediction not in (0, 1):
        raise ValueError(f"{model_name} returned unsupported class {prediction}.")
    return "phishing" if prediction == 0 else "legitimate"


def _classical_feature_importance(
    estimator: Any,
    feature_names: tuple[str, ...],
) -> list[dict[str, Any]]:
    importances = getattr(estimator, "feature_importances_", None)
    if importances is None:
        return []
    values = np.asarray(importances, dtype="float64")
    if values.shape != (len(feature_names),) or not np.isfinite(values).all():
        return []
    order = np.argsort(values)[::-1][:5]
    return [
        {"feature": feature_names[index], "importance": float(values[index])}
        for index in order
    ]


def scan_url(
    url: str,
    classical_model_dir: Path = DEFAULT_CLASSICAL_MODEL_DIR,
    quantum_model_dir: Path = DEFAULT_QUANTUM_MODEL_DIR,
) -> dict[str, Any]:
    """Validate, classify, and explain one URL without making network requests."""
    features = extract_url_features(url)
    if tuple(features) != FEATURE_NAMES:
        raise RuntimeError("Extracted URL features do not match the model schema.")
    feature_frame = pd.DataFrame(
        [[features[name] for name in FEATURE_NAMES]],
        columns=FEATURE_NAMES,
    )

    classical_estimator, classical_metadata = load_classical_model(
        "best",
        model_dir=Path(classical_model_dir),
    )
    classical_prediction = _prediction_name(
        classical_estimator.predict(feature_frame)[0],
        "Classical model",
    )
    classical_version = (
        f"{classical_metadata['model_key']}:{FEATURE_SCHEMA_VERSION}:"
        f"seed-{classical_metadata.get('random_state', 'unknown')}"
    )
    classical_result = {
        "available": True,
        "classification": classical_prediction,
        "model_version": classical_version,
        "confidence": None,
        "confidence_status": (
            "unavailable: model probabilities are not documented as calibrated"
        ),
    }

    quantum_paths = (
        Path(quantum_model_dir) / "qsvc.joblib",
        Path(quantum_model_dir) / "qsvc.json",
    )
    quantum_exists = tuple(path.is_file() for path in quantum_paths)
    quantum_prediction: str | None = None
    quantum_version: str | None = None
    if not any(quantum_exists):
        quantum_result = {
            "available": False,
            "classification": None,
            "model_version": None,
            "confidence": None,
            "confidence_status": "unavailable: no trained quantum model",
            "unavailable_reason": "not_trained",
        }
    elif not all(quantum_exists):
        raise RuntimeError("Quantum model artifacts are incomplete.")
    else:
        quantum_estimator, scaler, quantum_metadata = load_quantum_model(
            Path(quantum_model_dir)
        )
        quantum_input = pd.DataFrame([features])
        quantum_angles = transform_quantum_features(quantum_input, scaler)
        quantum_classes = np.asarray(quantum_estimator.classes_)
        if set(quantum_classes.tolist()) != {0, 1}:
            raise ValueError("Quantum model must support labels 0 and 1.")
        margin = float(np.asarray(quantum_estimator.decision_function(quantum_angles))[0])
        quantum_label = int(
            quantum_classes[1] if margin > 0 else quantum_classes[0]
        )
        quantum_prediction = _prediction_name(quantum_label, "Quantum model")
        quantum_version = (
            f"qsvc:{quantum_metadata['model_schema_version']}:"
            f"seed-{quantum_metadata.get('random_state', 'unknown')}"
        )
        quantum_result = {
            "available": True,
            "classification": quantum_prediction,
            "model_version": quantum_version,
            "confidence": None,
            "confidence_status": (
                "unavailable: QSVC decision margin is not a calibrated probability"
            ),
        }

    disagreement = (
        classical_prediction != quantum_prediction
        if quantum_prediction is not None
        else None
    )
    if disagreement:
        classification: Classification = "uncertain"
        decision_summary = (
            "The classical and quantum models disagree; the overall result is uncertain."
        )
    else:
        classification = classical_prediction
        decision_summary = (
            f"The available model result is {classification}; this is not a guarantee "
            "that the website is safe or malicious."
        )

    risk_indicator = _risk_indicator(features)
    evidence = [
        rule["description"] for rule in risk_indicator["rules_triggered"]
    ]
    if quantum_prediction is None:
        evidence.append(
            "The quantum model is unavailable, so only the classical model was compared."
        )
    elif disagreement:
        evidence.append(
            f"Classical model: {classical_prediction}; quantum model: "
            f"{quantum_prediction}."
        )
    else:
        evidence.append("The available classical and quantum predictions agree.")
    if not evidence:
        evidence.append(
            "No configured URL risk indicators were triggered; this does not establish safety."
        )

    return {
        "submitted_url": url,
        "classification": classification,
        "risk_indicator": risk_indicator,
        "classical_ml_result": classical_result,
        "quantum_ml_result": quantum_result,
        "model_disagreement": disagreement,
        "relevant_url_features": features,
        "explanation": {
            "summary": decision_summary,
            "evidence": evidence,
            "classical_global_feature_importance": _classical_feature_importance(
                classical_estimator,
                FEATURE_NAMES,
            ),
            "feature_importance_note": (
                "Classical importances are global model-level values, not causal "
                "explanations for this URL. No local causal attribution is claimed."
            ),
            "limitations": (
                "URL text only; the site was not visited or inspected. Model "
                "confidence is omitted because these artifacts do not contain a "
                "validated calibration step. HTTPS alone is not evidence of legitimacy."
            ),
        },
        "model_version": {
            "classical": classical_version,
            "quantum": quantum_version,
            "feature_schema": FEATURE_SCHEMA_VERSION,
        },
        "scan_timestamp": datetime.now(timezone.utc).isoformat(),
    }
