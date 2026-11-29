"""Configuration and runtime checks for the local Qiskit experiment."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from packaging.version import Version

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
DEFAULT_MODEL_DIR = PROJECT_ROOT / "models" / "quantum"

QUANTUM_FEATURE_NAMES = (
    "url_length",
    "subdomain_count",
    "https_scheme",
    "hostname_is_ip",
)
FEATURE_SCHEMA_VERSION = "url-only-v1"
QUANTUM_MODEL_SCHEMA_VERSION = "quantum-qsvc-v1"
RANDOM_STATE = 42
TRAIN_SAMPLES_PER_CLASS = 32
TEST_SAMPLES_PER_CLASS = 32
FEATURE_MAP_REPS = 1
SAMPLER_SHOTS = 256
QSVC_C = 1.0


def quantum_package_versions() -> dict[str, str]:
    """Return installed versions required to reproduce the experiment."""
    packages = ("qiskit", "qiskit-machine-learning", "scikit-learn")
    try:
        return {package: version(package) for package in packages}
    except PackageNotFoundError as error:
        raise RuntimeError(
            f"Missing required quantum package {error.name!r}; install "
            "requirements.txt in the active environment."
        ) from error


def validate_quantum_environment() -> dict[str, str]:
    """Reject versions that lack the feature-map and primitive APIs in use."""
    versions = quantum_package_versions()
    if Version(versions["qiskit"]) < Version("2.1"):
        raise RuntimeError(
            "This module requires qiskit>=2.1 for the supported zz_feature_map "
            "and StatevectorSampler APIs."
        )
    if Version(versions["qiskit-machine-learning"]) < Version("0.8"):
        raise RuntimeError("This module requires qiskit-machine-learning>=0.8.")
    return versions
