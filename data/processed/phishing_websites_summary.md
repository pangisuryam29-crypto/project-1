# Dataset summary: Phishing Websites

- **Source:** [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/327/phishing+websites)
- **UCI dataset ID:** 327
- **License:** [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)
- **Citation:** Mohammad, R. & McCluskey, L. (2012). Phishing Websites [Dataset]. UCI Machine Learning Repository. DOI: 10.24432/C51W2X.
- **Raw record count:** 11055
- **Raw columns:** 31
- **Exact duplicate rows:** 5206
- **Target column:** `result`
- **Source target distribution:** `{"1": 6157, "-1": 4898}`
- **Canonical distribution:** phishing 4898, legitimate 6157
- **Cleaned rows:** 11055
- **Cleaned class distribution:** `{"phishing": 4898, "legitimate": 6157}`
- **Preprocessing details:** `{"exact_duplicates_detected": 5206, "duplicates_removed": 0, "duplicate_feature_records": 5270, "rows_missing_target_removed": 0, "rows_without_any_feature_removed": 0, "dropped_all_missing_features": [], "split_strategy": "stratified_group_split:identical_feature_vectors", "train_records": 8843, "test_records": 2212, "feature_count": 30, "overlapping_group_count": 0}`
- **Train/test rows:** 8843 / 2212
- **Preprocessing:** complete

## Missing values

"None"

## Columns

`having_ip_address`, `url_length`, `shortining_service`, `having_at_symbol`, `double_slash_redirecting`, `prefix_suffix`, `having_sub_domain`, `sslfinal_state`, `domain_registration_length`, `favicon`, `port`, `https_token`, `request_url`, `url_of_anchor`, `links_in_tags`, `sfh`, `submitting_to_email`, `abnormal_url`, `redirect`, `on_mouseover`, `rightclick`, `popupwindow`, `iframe`, `age_of_domain`, `dnsrecord`, `web_traffic`, `page_rank`, `google_index`, `links_pointing_to_page`, `statistical_report`, `result`

See the accompanying PNG for class distribution and missing-value plots.
