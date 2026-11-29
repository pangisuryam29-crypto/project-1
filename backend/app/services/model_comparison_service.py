"""Read actual persisted classical and quantum model comparison results."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ml.classical_train import DEFAULT_MODEL_DIR as DEFAULT_CLASSICAL_MODEL_DIR
from quantum_ml.quantum_config import DEFAULT_MODEL_DIR as DEFAULT_QUANTUM_MODEL_DIR


def load_model_comparison(
    classical_model_dir: Path = DEFAULT_CLASSICAL_MODEL_DIR,
    quantum_model_dir: Path = DEFAULT_QUANTUM_MODEL_DIR,
) -> dict[str, Any]:
    classical_path = Path(classical_model_dir) / "model_comparison.json"
    if not classical_path.is_file():
        raise FileNotFoundError("Classical model comparison has not been generated.")
    classical = json.loads(classical_path.read_text(encoding="utf-8"))

    quantum_path = Path(quantum_model_dir) / "quantum_comparison.json"
    if not quantum_path.is_file():
        quantum = {"available": False, "reason": "not_trained", "models": []}
    else:
        quantum = json.loads(quantum_path.read_text(encoding="utf-8"))
    return {"classical": classical, "quantum": quantum}
