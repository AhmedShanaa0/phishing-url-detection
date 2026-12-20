# Data

The dataset is **not** included in this repository.

1. Download **PhiUSIIL_Phishing_URL_Dataset.csv** from the
   [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset).
2. Put it in this folder: `data/PhiUSIIL_Phishing_URL_Dataset.csv`.

| Stage | Shape |
|---|---|
| Raw file | 235,795 rows x 56 columns |
| After dropping `FILENAME`, `URL`, `Domain`, `Title` | 235,795 rows x 52 columns |
| After removing duplicated rows | 234,987 rows (51 features + `label`) |
| Train / test (80% / 20%) | 187,989 / 46,998 rows |

* `label`: `1` = legitimate, `0` = phishing.
* 50 numeric features (URL statistics, page structure, flags such as `IsHTTPS`, `HasFavicon`, `HasPasswordField`)
  and one categorical feature, `TLD`.
* No missing values.
