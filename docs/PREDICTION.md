# Prediction and explainable output

`POST /api/predict` accepts a JSON body containing an absolute HTTP(S) URL:

```json
{"url": "https://shop.example.com/account"}
```

The endpoint validates and parses the URL locally. It does not resolve, fetch,
or execute the submitted URL. It returns URL-only features, the saved classical
model's prediction, and a quantum prediction when both quantum artifacts exist.
If the quantum model has not been trained, its result is explicitly marked
unavailable; a partially present or incompatible model is an error, not a
success-shaped fallback.

## Classification and confidence

The output classification follows the available models. When the classical and
quantum predictions disagree, the overall classification is `uncertain`. If the
quantum model is absent, only the classical result is returned and model
disagreement is `null`.

Both current trained artifacts lack validated probability calibration.
Consequently, `confidence` is `null` for both model results. The classical
Random Forest's raw `predict_proba` output and the QSVC's decision margin are
not shown as confidence or probability.

## Transparent risk indicator

The deterministic indicator adds these points and caps the total at 100:

| URL condition | Points |
| --- | ---: |
| IP address used as hostname | 25 |
| Embedded user information | 25 |
| HTTPS token in hostname while scheme is not HTTPS | 20 |
| Punycode hostname | 15 |
| Three or more estimated subdomains | 15 |
| Repeated slash in URL path | 10 |
| URL length at least 100 characters | 10 |
| Non-HTTPS scheme | 10 |

Categories are low (0–19), moderate (20–49), and high (50–100). HTTPS never
subtracts risk; HTTP adds only one weak indicator. The score is a transparent
rule tally, not a probability, reputation check, or verdict.

The explanation lists triggered rules and whether the two model predictions
agree. Classical feature importances are included when the estimator supports
them; they are global model-level importances, not per-URL causal attributions.
No causal attribution is claimed for the quantum model. No output guarantees
that a website is safe.

## Run

Train models first as documented in [classical models](../README.md#train-and-use-classical-models)
and [quantum models](QUANTUM_ML.md), then start the API following [setup](SETUP.md).
The interactive API documentation is available at `/docs`.
