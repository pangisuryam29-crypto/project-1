# Small quantum-kernel experiment

The quantum module runs a local Qiskit `StatevectorSampler` simulation. It
requires no cloud account, paid service, or quantum hardware. The current tested
API is Qiskit 2.6.2 and Qiskit Machine Learning 0.9.1; `requirements.txt`
requires Qiskit 2.1 or later because the implementation uses the supported
`zz_feature_map` function and `StatevectorSampler`. Qiskit Aer is not required.

## Run

From the project root, after generating the PhiUSIIL URL-only partitions:

```powershell
.\.venv\Scripts\python.exe -m ml.url_features --dataset phiusiil
.\.venv\Scripts\python.exe -m quantum_ml.quantum_train
.\.venv\Scripts\python.exe -m quantum_ml.quantum_predict --url "https://example.com"
```

By default, the experiment takes 32 records per class from each of the
pre-existing domain-disjoint train and test partitions. Sampling is
deterministic (seed 42). Both QSVC and the classical RBF-SVC baseline use the
same sampled rows and four URL-only features: `url_length`, `subdomain_count`,
`https_scheme`, and `hostname_is_ip`. The feature map uses four qubits, one
linear-entanglement ZZ repetition, and a 256-shot local sampler. Change sample
sizes or shots with the CLI options shown by `--help`; increasing the sample
size raises kernel computation cost rapidly.

StandardScaler is fitted only on the sampled training data. Its outputs are
mapped to bounded rotation angles by `pi * tanh(z)`. The model, scaler, Qiskit
versions, feature schema, run parameters, timing, metrics, and comparison
artifacts are written under `models/quantum/`.

## Interpretation and computational limits

The fidelity kernel evaluates pairwise sample similarities, so kernel work
grows quadratically with the training sample count and also scales with the
number of shots and circuit depth. Reported fit/prediction time is local
wall-clock time and depends on the computer and installed libraries; it is not
a hardware-independent cost estimate.

## Measured small run

With Qiskit 2.6.2 / Qiskit Machine Learning 0.9.1, seed 42, 256 shots, and 64
training plus 64 test records, QSVC achieved 0.8594 accuracy and 0.8701 phishing
ROC-AUC. The classical RBF-SVC on the exact same rows achieved 0.8594 accuracy
and 0.9727 ROC-AUC. On this run, QSVC fit took 8.903 seconds and prediction
took 20.775 seconds; the classical baseline took 0.003 seconds for each.
These are observed local timings, not general hardware benchmarks. The complete
metrics and confusion matrices are saved in `models/quantum/`.

The generated comparison evaluates the quantum model against a classical RBF
SVC on the same reduced feature subset and sampled train/test records. This
small experiment demonstrates working Qiskit APIs and enables a fair
same-sample comparison, but is not a statistically conclusive benchmark and
does not demonstrate quantum advantage. QSVC decision margins are not calibrated
probabilities. The URL-only data and features also have the limitations
documented in [URL feature extraction](URL_FEATURES.md).
