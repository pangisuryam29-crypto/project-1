"""Local fidelity quantum-kernel construction."""

from __future__ import annotations

from qiskit.circuit.library import zz_feature_map
from qiskit.primitives import StatevectorSampler
from qiskit_machine_learning.kernels import FidelityQuantumKernel
from qiskit_machine_learning.state_fidelities import ComputeUncompute

from quantum_ml.quantum_config import (
    FEATURE_MAP_REPS,
    QUANTUM_FEATURE_NAMES,
    RANDOM_STATE,
    SAMPLER_SHOTS,
    validate_quantum_environment,
)


def build_quantum_kernel(
    random_state: int = RANDOM_STATE,
    shots: int = SAMPLER_SHOTS,
) -> FidelityQuantumKernel:
    """Build a reproducible ZZ fidelity kernel on a local statevector sampler."""
    if shots < 1:
        raise ValueError("Sampler shots must be a positive integer.")
    validate_quantum_environment()
    feature_map = zz_feature_map(
        feature_dimension=len(QUANTUM_FEATURE_NAMES),
        reps=FEATURE_MAP_REPS,
        entanglement="linear",
    )
    sampler = StatevectorSampler(default_shots=shots, seed=random_state)
    fidelity = ComputeUncompute(sampler=sampler)
    return FidelityQuantumKernel(
        feature_map=feature_map,
        fidelity=fidelity,
        enforce_psd=True,
        evaluate_duplicates="off_diagonal",
    )
