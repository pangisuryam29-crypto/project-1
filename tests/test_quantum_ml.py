import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import StandardScaler

from quantum_ml.quantum_config import QUANTUM_FEATURE_NAMES, validate_quantum_environment
from quantum_ml.quantum_evaluation import evaluate_predictions
from quantum_ml.quantum_features import (
    fit_quantum_scaler,
    select_quantum_features,
    transform_quantum_features,
)
from quantum_ml.quantum_kernel import build_quantum_kernel


def _feature_frame(rows: int = 4) -> pd.DataFrame:
    values = {
        "url_length": np.arange(rows, dtype="int64") + 10,
        "subdomain_count": np.arange(rows, dtype="int64") % 3,
        "https_scheme": np.arange(rows, dtype="int64") % 2,
        "hostname_is_ip": np.arange(rows, dtype="int64") % 2,
        "irrelevant_feature": np.ones(rows),
    }
    return pd.DataFrame(values)


def test_quantum_features_are_ordered_scaled_and_bounded() -> None:
    features = _feature_frame()

    selected = select_quantum_features(features)
    scaler = fit_quantum_scaler(features)
    transformed = transform_quantum_features(features, scaler)

    assert tuple(selected.columns) == QUANTUM_FEATURE_NAMES
    assert transformed.shape == (len(features), len(QUANTUM_FEATURE_NAMES))
    assert np.isfinite(transformed).all()
    assert np.all(transformed >= -np.pi)
    assert np.all(transformed <= np.pi)


def test_quantum_features_reject_missing_and_non_finite_values() -> None:
    with pytest.raises(ValueError, match="missing columns"):
        select_quantum_features(pd.DataFrame({"url_length": [1]}))
    bad = _feature_frame()
    bad.loc[0, "https_scheme"] = np.nan
    with pytest.raises(ValueError, match="finite"):
        select_quantum_features(bad)


def test_quantum_environment_and_kernel_api_work_locally() -> None:
    versions = validate_quantum_environment()
    assert versions["qiskit"]
    kernel = build_quantum_kernel(random_state=7, shots=64)

    matrix = kernel.evaluate(np.array([[0.1, 0.2, 0.3, 0.4], [0.2, 0.3, 0.4, 0.5]]))

    assert matrix.shape == (2, 2)
    assert np.allclose(matrix, matrix.T)
    assert np.allclose(np.diag(matrix), 1.0)


def test_quantum_metrics_treat_phishing_as_positive() -> None:
    result = evaluate_predictions(
        "test",
        labels=[0, 1, 0, 1],
        predictions=[0, 1, 0, 1],
        phishing_scores=[0.9, 0.1, 0.8, 0.2],
        fit_seconds=1.0,
        predict_seconds=0.1,
    )

    assert result["test_precision_phishing"] == 1.0
    assert result["test_recall_phishing"] == 1.0
    assert result["test_f1_phishing"] == 1.0
    assert result["test_roc_auc_phishing"] == 1.0
    assert result["confusion_matrix"] == [[2, 0], [0, 2]]


def test_scaler_schema_mismatch_is_rejected() -> None:
    with pytest.raises(ValueError, match="does not match"):
        transform_quantum_features(_feature_frame(), StandardScaler().fit([[1, 2]]))
