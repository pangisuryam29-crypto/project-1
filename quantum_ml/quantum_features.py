"""Leakage-safe reduction and scaling for quantum feature-map inputs."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from quantum_ml.quantum_config import QUANTUM_FEATURE_NAMES


def select_quantum_features(features: pd.DataFrame) -> pd.DataFrame:
    """Select the fixed, documented four-feature subset in stable order."""
    missing = [name for name in QUANTUM_FEATURE_NAMES if name not in features]
    if missing:
        raise ValueError(f"Quantum feature input is missing columns: {missing}.")
    selected = features.loc[:, list(QUANTUM_FEATURE_NAMES)].copy()
    values = selected.to_numpy(dtype="float64")
    if not np.isfinite(values).all():
        raise ValueError("Quantum features must contain only finite numeric values.")
    return selected


def fit_quantum_scaler(training_features: pd.DataFrame) -> StandardScaler:
    """Fit scaling statistics on the sampled training data only."""
    selected = select_quantum_features(training_features)
    if selected.empty:
        raise ValueError("Cannot fit the quantum scaler on empty training data.")
    return StandardScaler().fit(selected)


def transform_quantum_features(
    features: pd.DataFrame,
    scaler: Any,
) -> np.ndarray:
    """Scale with training-only statistics and bound angles to [-pi, pi]."""
    selected = select_quantum_features(features)
    if getattr(scaler, "n_features_in_", None) != len(QUANTUM_FEATURE_NAMES):
        raise ValueError("Quantum scaler does not match the selected feature schema.")
    scaled = scaler.transform(selected)
    return (np.pi * np.tanh(scaled)).astype("float64", copy=False)
