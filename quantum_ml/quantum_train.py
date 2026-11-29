"""Run a small, domain-disjoint Qiskit QSVC experiment and classical baseline."""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from ml.classical_train import _read_model_data
from quantum_ml.quantum_config import (
    DEFAULT_MODEL_DIR,
    DEFAULT_PROCESSED_DIR,
    FEATURE_MAP_REPS,
    FEATURE_SCHEMA_VERSION,
    QUANTUM_FEATURE_NAMES,
    QUANTUM_MODEL_SCHEMA_VERSION,
    QSVC_C,
    RANDOM_STATE,
    SAMPLER_SHOTS,
    TEST_SAMPLES_PER_CLASS,
    TRAIN_SAMPLES_PER_CLASS,
    validate_quantum_environment,
)
from quantum_ml.quantum_evaluation import evaluate_predictions, save_quantum_evaluation
from quantum_ml.quantum_features import (
    fit_quantum_scaler,
    select_quantum_features,
    transform_quantum_features,
)
from quantum_ml.quantum_kernel import build_quantum_kernel

logger = logging.getLogger(__name__)


def _balanced_sample(
    features: Any,
    labels: Any,
    samples_per_class: int,
    random_state: int,
) -> tuple[Any, Any]:
    """Select a deterministic, class-balanced sample from one fixed partition."""
    if samples_per_class < 2:
        raise ValueError("At least two examples per class are required.")
    labels_array = np.asarray(labels, dtype="int8")
    generator = np.random.default_rng(random_state)
    selected_indices: list[int] = []
    for label in (0, 1):
        candidates = np.flatnonzero(labels_array == label)
        if len(candidates) < samples_per_class:
            raise ValueError(
                f"Class {label} has {len(candidates)} rows; "
                f"{samples_per_class} are required."
            )
        selected_indices.extend(
            generator.choice(candidates, size=samples_per_class, replace=False).tolist()
        )
    generator.shuffle(selected_indices)
    return (
        features.iloc[selected_indices].reset_index(drop=True),
        labels.iloc[selected_indices].reset_index(drop=True),
    )


def _binary_predictions_and_phishing_scores(
    estimator: Any,
    transformed_features: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Use one kernel evaluation for both class predictions and ROC scores."""
    classes = np.asarray(estimator.classes_)
    if set(classes.tolist()) != {0, 1}:
        raise ValueError("Quantum estimator must be trained on labels 0 and 1.")
    margins = np.asarray(estimator.decision_function(transformed_features))
    if margins.ndim != 1:
        raise ValueError("Only binary QSVC decision margins are supported.")
    predictions = np.where(margins > 0, classes[1], classes[0]).astype("int8")
    phishing_scores = -margins if classes[1] == 1 else margins
    return predictions, phishing_scores


def train_quantum_model(
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
    model_dir: Path = DEFAULT_MODEL_DIR,
    train_samples_per_class: int = TRAIN_SAMPLES_PER_CLASS,
    test_samples_per_class: int = TEST_SAMPLES_PER_CLASS,
    random_state: int = RANDOM_STATE,
    shots: int = SAMPLER_SHOTS,
) -> dict[str, Any]:
    """Train QSVC and an RBF-SVC baseline on the same small sampled split."""
    versions = validate_quantum_environment()
    x_train, y_train, x_test, y_test, _ = _read_model_data(Path(processed_dir))
    train_features, train_labels = _balanced_sample(
        select_quantum_features(x_train),
        y_train,
        train_samples_per_class,
        random_state,
    )
    test_features, test_labels = _balanced_sample(
        select_quantum_features(x_test),
        y_test,
        test_samples_per_class,
        random_state + 1,
    )

    scaler = fit_quantum_scaler(train_features)
    started = time.perf_counter()
    train_angles = transform_quantum_features(train_features, scaler)
    test_angles = transform_quantum_features(test_features, scaler)
    preprocessing_seconds = time.perf_counter() - started

    quantum_kernel = build_quantum_kernel(random_state=random_state, shots=shots)
    from qiskit_machine_learning.algorithms import QSVC

    quantum_model = QSVC(quantum_kernel=quantum_kernel, C=QSVC_C)
    started = time.perf_counter()
    quantum_model.fit(train_angles, train_labels.to_numpy())
    quantum_fit_seconds = time.perf_counter() - started
    started = time.perf_counter()
    quantum_predictions, quantum_scores = _binary_predictions_and_phishing_scores(
        quantum_model,
        test_angles,
    )
    quantum_predict_seconds = time.perf_counter() - started
    quantum_result = evaluate_predictions(
        "QSVC (ZZ fidelity kernel)",
        test_labels,
        quantum_predictions,
        quantum_scores,
        quantum_fit_seconds + preprocessing_seconds,
        quantum_predict_seconds,
    )

    classical_model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("classifier", SVC(kernel="rbf", C=QSVC_C)),
        ]
    )
    started = time.perf_counter()
    classical_model.fit(train_features, train_labels)
    classical_fit_seconds = time.perf_counter() - started
    started = time.perf_counter()
    classical_predictions = classical_model.predict(test_features).astype("int8")
    margins = np.asarray(classical_model.decision_function(test_features))
    classical_scores = -margins if classical_model.classes_[1] == 1 else margins
    classical_predict_seconds = time.perf_counter() - started
    classical_result = evaluate_predictions(
        "Classical RBF SVC",
        test_labels,
        classical_predictions,
        classical_scores,
        classical_fit_seconds,
        classical_predict_seconds,
    )

    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / "qsvc.joblib"
    metadata_path = model_dir / "qsvc.json"
    joblib.dump({"model": quantum_model, "scaler": scaler}, model_path, compress=3)

    feature_map = quantum_kernel.feature_map
    training_record_count = len(train_labels)
    test_record_count = len(test_labels)
    metadata = {
        "model_schema_version": QUANTUM_MODEL_SCHEMA_VERSION,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "feature_names": list(QUANTUM_FEATURE_NAMES),
        "label_mapping": {"0": "phishing", "1": "legitimate"},
        "dataset": "PhiUSIIL URL-only",
        "source_partitions": "existing domain-disjoint train/test CSVs",
        "versions": versions,
        "simulator": "Qiskit StatevectorSampler (local, no paid hardware)",
        "feature_map": "ZZFeatureMap via qiskit.circuit.library.zz_feature_map",
        "feature_map_reps": FEATURE_MAP_REPS,
        "feature_map_entanglement": "linear",
        "qubits": len(QUANTUM_FEATURE_NAMES),
        "shots": shots,
        "random_state": random_state,
        "qsvc_c": QSVC_C,
        "training_records": training_record_count,
        "test_records": test_record_count,
        "samples_per_class": {
            "training": train_samples_per_class,
            "test": test_samples_per_class,
        },
        "preprocessing": "StandardScaler fit on quantum training sample; angles=pi*tanh(z)",
        "preprocessing_fit_seconds": preprocessing_seconds,
        "kernel_fit_seconds": quantum_fit_seconds,
        "predict_seconds": quantum_predict_seconds,
        "feature_map_depth": int(feature_map.depth()),
        "feature_map_operations": {
            str(name): int(count) for name, count in feature_map.count_ops().items()
        },
        "kernel_matrix_entries_requested": {
            "training": training_record_count**2,
            "test": test_record_count * training_record_count,
        },
        "model_file": model_path.name,
        "test_metrics": quantum_result,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    results = [quantum_result, classical_result]
    evaluation_paths = save_quantum_evaluation(results, model_dir, metadata)
    logger.info(
        "QSVC test ROC-AUC=%.4f, fit %.2fs; classical RBF SVC ROC-AUC=%.4f",
        quantum_result["test_roc_auc_phishing"],
        quantum_result["fit_seconds"],
        classical_result["test_roc_auc_phishing"],
    )
    return {
        "metadata": metadata,
        "models": results,
        "model_path": model_path,
        "metadata_path": metadata_path,
        **evaluation_paths,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed-dir", type=Path, default=DEFAULT_PROCESSED_DIR)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument(
        "--train-samples-per-class",
        type=int,
        default=TRAIN_SAMPLES_PER_CLASS,
    )
    parser.add_argument(
        "--test-samples-per-class",
        type=int,
        default=TEST_SAMPLES_PER_CLASS,
    )
    parser.add_argument("--random-state", type=int, default=RANDOM_STATE)
    parser.add_argument("--shots", type=int, default=SAMPLER_SHOTS)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    result = train_quantum_model(
        processed_dir=args.processed_dir,
        model_dir=args.model_dir,
        train_samples_per_class=args.train_samples_per_class,
        test_samples_per_class=args.test_samples_per_class,
        random_state=args.random_state,
        shots=args.shots,
    )
    print(f"QSVC model saved to {result['model_path']}")
    print(f"Comparison report: {result['report']}")


if __name__ == "__main__":
    main()
