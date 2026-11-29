# Small quantum-kernel experiment

- **Dataset:** PhiUSIIL URL-only
- **Feature schema:** url-only-v1
- **Selected features:** url_length, subdomain_count, https_scheme, hostname_is_ip
- **Training/test sample sizes:** 64 / 64
- **Qiskit / Qiskit ML:** 2.6.2 / 0.9.1
- **Local simulator:** Qiskit StatevectorSampler (local, no paid hardware)
- **Kernel setup:** ZZFeatureMap via qiskit.circuit.library.zz_feature_map; 256 shots; seed 42
- **Positive class:** phishing (label 0)

| Model | Accuracy | Phishing precision | Phishing recall | Phishing F1 | Phishing ROC-AUC | Fit seconds | Predict seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| QSVC (ZZ fidelity kernel) | 0.8594 | 0.8286 | 0.9062 | 0.8657 | 0.8701 | 8.903 | 20.775 |
| Classical RBF SVC | 0.8594 | 1.0000 | 0.7188 | 0.8364 | 0.9727 | 0.003 | 0.003 |

This deliberately small sample is for reproducible API and method comparison, not a statistically conclusive benchmark. Both models use the same domain-disjoint source split, selected features, and sampled rows. The kernel cost grows quadratically with training sample count; results do not demonstrate quantum advantage.
