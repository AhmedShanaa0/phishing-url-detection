# Phishing Website Detection: five classifiers, one prediction

[![CI](https://github.com/AhmedShanaa0/phishing-url-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/AhmedShanaa0/phishing-url-detection/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

Classifying websites as **phishing** or **legitimate** from URL and page features. Five classifiers (Decision Tree,
KNN, Logistic Regression, Random Forest and SVM) are trained on the same split and combined into one prediction by
**majority vote**.

> **Dataset:** [PhiUSIIL Phishing URL Dataset](https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset)
> (UCI Machine Learning Repository). The data is not stored in this repo, see [`data/README.md`](data/README.md).

## Results

Accuracy on the held-out test set (20% of the data, 46,998 rows). Label `0` = phishing, `1` = legitimate.

| Model | Accuracy | Misclassified rows |
|---|---|---|
| Decision Tree | 1.00000 | 0 |
| Random Forest | 0.99998 | 1 |
| Logistic Regression | 0.99985 | 7 |
| SVM | 0.99974 | 12 |
| KNN | 0.99891 | 51 |
| **Majority vote (5 models)** | TBD | TBD |

The majority-vote row is computed when you run the notebook or `phishing-train`; the numbers for every model are
then written to [`reports/metrics.json`](reports/metrics.json).

Prediction time for the whole test set differs a lot: about 0.01 s for Logistic Regression, 11 s for SVM and
about 16 minutes for KNN (brute-force cosine distance on ~188k training rows).

## Approach

1. **Cleaning:** drop the identifier and text columns (`FILENAME`, `URL`, `Domain`, `Title`) and the duplicated rows.
2. **EDA:** class balance, feature distributions, IQR outlier counts.
3. **Split:** 80% train / 20% test with a fixed `random_state`, so every model sees the same rows.
4. **Preprocessing:** `StandardScaler` for the numeric columns, `OneHotEncoder` for `TLD` (categories with fewer than
   10 rows are grouped); fit on the training set only. The leakage check finds 0 rows shared by train and test.
5. **Models:** Decision Tree, KNN (5 neighbors, cosine, brute force), Logistic Regression, Random Forest
   (500 trees) and SVM, all as in the original notebooks.
6. **Ensemble:** every model votes on every row and the class chosen by at least 3 of the 5 wins. An odd number of
   voters means there are no ties.

## Project structure

```
.
├── notebooks/
│   └── 01_eda_and_modeling.ipynb   # EDA, the five models and the ensemble, with the results of the original runs
├── src/phishing_detection/         # the same pipeline as an installable package
│   ├── config.py                   #   paths, constants, class names
│   ├── data.py                     #   loading, cleaning, split
│   ├── preprocessing.py            #   scaler + encoder
│   ├── models.py                   #   the five classifiers
│   ├── ensemble.py                 #   majority vote
│   ├── metrics.py                  #   accuracy, errors, phishing precision / recall / F1
│   ├── train.py                    #   command line: train, vote, save   (phishing-train)
│   └── predict.py                  #   command line: classify new rows   (phishing-predict)
├── tests/                          # pytest, runs on small synthetic data
├── data/                           # put the dataset CSV here (git-ignored)
├── models/                         # saved models (git-ignored)
├── reports/                        # metrics.json
├── .github/                        # CI workflow + Dependabot
├── pyproject.toml                  # dependencies, tool config, the two commands
├── uv.lock                         # exact versions, for reproducible installs
└── .pre-commit-config.yaml
```

## Quickstart

This project uses [uv](https://docs.astral.sh/uv/) (install: `winget install --id=astral-sh.uv -e` on Windows,
`brew install uv` on macOS).

```bash
git clone https://github.com/AhmedShanaa0/phishing-url-detection.git
cd phishing-url-detection

uv sync --extra notebooks        # creates .venv with the exact locked versions

# put data/PhiUSIIL_Phishing_URL_Dataset.csv in place (see data/README.md), then either:
uv run jupyter lab               # open notebooks/01_eda_and_modeling.ipynb
uv run phishing-train --max-rows 20000    # quick run on a random subset
uv run phishing-train                     # full run (slow: KNN and SVM)
```

`phishing-train` trains the five models, prints each score, applies the majority vote and saves
`models/phishing_models.joblib` and `reports/metrics.json`.

### Classify new websites

```bash
uv run phishing-predict new_sites.csv -o predictions.csv
```

The CSV needs the same feature columns as the training data (the page-level features such as `NoOfImage` or
`LineOfCode` are computed from the page itself, so a bare URL is not enough). The output has one column per model, the
majority-vote `prediction` (0 / 1) and `prediction_label`.

Without uv: `pip install -e ".[notebooks]"` also works.

## Development

```bash
uv sync                          # includes the dev tools (pytest, ruff, pre-commit)
uv run ruff check . && uv run ruff format --check .
uv run pytest
uv run pre-commit install        # optional: lint and format on every commit
```

CI runs the same checks on every push and pull request.

## Notes

* The scores are almost perfect. In the Decision Tree, a single feature (`URLSimilarityIndex`) carries about 98.6% of
  the total importance, so the models mostly agree and the differences between them are a handful of rows out of 46,998.
* The Decision Tree is created without a `random_state` (as in the original notebook), so its result can vary slightly
  between runs.
* Results come from a single 80/20 split, not from cross-validation.

## Ideas for improvement

* Check how the models behave without `URLSimilarityIndex`, and add cross-validation.
* Soft voting or stacking (using predicted probabilities) instead of a hard majority vote.
* Tune the hyperparameters; only Random Forest and KNN are set explicitly, the others use the defaults.
* KNN is by far the slowest model and the least accurate; an approximate nearest-neighbor search, or dropping it from
  the vote (use `--models` with 3 models), would speed things up.

## License

MIT, see [LICENSE](LICENSE).
