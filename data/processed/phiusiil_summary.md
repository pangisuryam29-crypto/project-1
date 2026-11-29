# Dataset summary: PhiUSIIL Phishing URL (Website)

- **Source:** [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset)
- **UCI dataset ID:** 967
- **License:** [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)
- **Citation:** Prasad, A. & Chandra, S. (2024). PhiUSIIL Phishing URL (Website) [Dataset]. UCI Machine Learning Repository.
- **Raw record count:** 235795
- **Raw columns:** 56
- **Exact duplicate rows:** 0
- **Target column:** `label`
- **Source target distribution:** `{"1": 134850, "0": 100945}`
- **Canonical distribution:** phishing 100945, legitimate 134850
- **Cleaned rows:** 235795
- **Cleaned class distribution:** `{"phishing": 100945, "legitimate": 134850}`
- **Preprocessing details:** `{"exact_duplicates_detected": 0, "duplicates_removed": 0, "duplicate_feature_records": 808, "rows_missing_target_removed": 0, "rows_without_any_feature_removed": 0, "dropped_all_missing_features": [], "split_strategy": "group_shuffle_split:Domain", "train_records": 189074, "test_records": 46721, "feature_count": 702, "overlapping_group_count": 0}`
- **Train/test rows:** 189074 / 46721
- **Preprocessing:** complete

## Missing values

"None"

## Columns

`FILENAME`, `URL`, `URLLength`, `Domain`, `DomainLength`, `IsDomainIP`, `TLD`, `URLSimilarityIndex`, `CharContinuationRate`, `TLDLegitimateProb`, `URLCharProb`, `TLDLength`, `NoOfSubDomain`, `HasObfuscation`, `NoOfObfuscatedChar`, `ObfuscationRatio`, `NoOfLettersInURL`, `LetterRatioInURL`, `NoOfDegitsInURL`, `DegitRatioInURL`, `NoOfEqualsInURL`, `NoOfQMarkInURL`, `NoOfAmpersandInURL`, `NoOfOtherSpecialCharsInURL`, `SpacialCharRatioInURL`, `IsHTTPS`, `LineOfCode`, `LargestLineLength`, `HasTitle`, `Title`, `DomainTitleMatchScore`, `URLTitleMatchScore`, `HasFavicon`, `Robots`, `IsResponsive`, `NoOfURLRedirect`, `NoOfSelfRedirect`, `HasDescription`, `NoOfPopup`, `NoOfiFrame`, `HasExternalFormSubmit`, `HasSocialNet`, `HasSubmitButton`, `HasHiddenFields`, `HasPasswordField`, `Bank`, `Pay`, `Crypto`, `HasCopyrightInfo`, `NoOfImage`, `NoOfCSS`, `NoOfJS`, `NoOfSelfRef`, `NoOfEmptyRef`, `NoOfExternalRef`, `label`

See the accompanying PNG for class distribution and missing-value plots.
