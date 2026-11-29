# Classical model comparison

- **Selected model:** Random Forest (`random_forest`)
- **Selection criterion:** highest mean 3-fold training CV ROC-AUC for phishing
- **Held-out test metrics used for selection:** No
- **Positive class:** phishing (label 0)

| Model | CV ROC-AUC (mean ± std) | Test accuracy | Test precision (phishing) | Test recall (phishing) | Test F1 (phishing) | Test ROC-AUC (phishing) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Random Forest | 0.9975 ± 0.0002 | 0.9964 | 0.9992 | 0.9922 | 0.9957 | 0.9983 |
| Logistic Regression | 0.9968 ± 0.0001 | 0.9938 | 0.9997 | 0.9856 | 0.9926 | 0.9974 |
| Support Vector Machine (linear) | 0.9968 ± 0.0002 | 0.9933 | 1.0000 | 0.9841 | 0.9920 | 0.9973 |
| Decision Tree | 0.9968 ± 0.0002 | 0.9960 | 0.9983 | 0.9922 | 0.9952 | 0.9977 |

The test metrics are reported for comparison only. The selected model is chosen solely using grouped cross-validation on training data; the held-out test partition is not used for model selection.
