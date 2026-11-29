# UCI phishing dataset workflow

## Sources and labels

The collection code uses the official UCI Machine Learning Repository API via
`ucimlrepo`, with fixed dataset IDs and no fallback source:

| Dataset key | Official source | UCI ID | Official records | Source labels | License |
| --- | --- | ---: | ---: | --- | --- |
| `phiusiil` | [PhiUSIIL Phishing URL (Website)](https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset) | 967 | 235,795 | `0` phishing, `1` legitimate | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| `phishing_websites` | [Phishing Websites](https://archive.ics.uci.edu/dataset/327/phishing+websites) | 327 | 11,055 | `-1` phishing, `1` legitimate | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |

Counts are the counts published on each UCI dataset page. After fetching, the
loader records the actual downloaded record count and source-label distribution
in `data/raw/<dataset>_source.json`; these actual counts, rather than published
figures, should be used in a submitted experiment. Both sources require
attribution. Their repository pages contain the dataset citations and
additional feature descriptions.

The pipeline standardizes target labels to `0 = phishing` and
`1 = legitimate`. Unsupported target labels cause an error; missing target rows,
and rows with no usable feature values are counted and removed during cleaning.
Exact duplicate records are counted and retained so repeated source
observations do not silently alter class weighting; identical feature vectors
are kept within one split to prevent train/test leakage.

## Run from the project root

Windows PowerShell using the project virtual environment:

```powershell
.\.venv\Scripts\python.exe -m ml.dataset_loader --dataset phiusiil
.\.venv\Scripts\python.exe -m ml.preprocessing --dataset phiusiil
.\.venv\Scripts\python.exe -m ml.dataset_analysis --dataset phiusiil
```

To fetch the additional benchmark, explicitly substitute
`phishing_websites` in each command. A failed request raises a download error;
the module will not silently fetch the other dataset.

## Outputs

- `data/raw/<dataset>.csv`: source records as returned by the UCI API.
- `data/raw/<dataset>_source.json`: UCI ID, citation, source URL, license,
  actual record count, columns, and observed source-label counts.
- `data/processed/<dataset>_cleaned.csv`: cleaned rows with canonical labels.
- `data/processed/<dataset>_train.csv` and `_test.csv`: encoded model inputs
  and labels, with identical feature columns.
- `data/processed/<dataset>_preprocessing.json`: cleaning counts, class
  distribution, split details, and encoding configuration.
- `data/processed/<dataset>_summary.json` and `_summary.md`: source
  provenance, columns, missingness, duplicates, class counts, and split sizes.
- `data/processed/<dataset>_analysis.png`: class distribution and missing-value
  visualization.
- For PhiUSIIL, `python -m ml.url_features --dataset phiusiil` additionally
  creates `phiusiil_url_features_cleaned.csv`, `_train.csv`, `_test.csv`, and
  `_preprocessing.json`. These contain the URL-only runtime feature schema,
  rather than the original dataset's page-derived columns.

When a `Domain`, `hostname`, `host`, or URL column is available, the pipeline
uses it only as a split group (URL/domain identifiers are excluded from model
features) and verifies that no group occurs in both splits. If a dataset has
no domain data but contains repeated model-feature vectors, identical vectors
are grouped and assigned to one split. Otherwise, a stratified random split is
used. Numeric imputation medians and categorical encodings are fitted using
training rows only; unseen test categories are encoded as all-zero values for
that category group.

The report accurately reflects downloaded records and their distributions.
Published UCI record counts are descriptive source metadata and are not
presented as proof that a download completed.

The UCI Phishing Websites benchmark has no URL column, so it cannot produce
URL-only training examples. Its original 30-feature benchmark remains
available, but is not compatible with the URL-only inference contract.
