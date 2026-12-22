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

Accuracy on the held-out test set (stratified 20% split, 46,998 rows: 20,028 phishing, 26,970 legitimate).
Label `0` = phishing, `1` = legitimate. Full precision/recall/F1 and confusion matrices are in
[`reports/metrics.json`](reports/metrics.json).

| Model | Accuracy | Misclassified rows | Phishing precision | Phishing recall | Phishing F1 |
|---|---|---|---|---|---|
| Decision Tree | 1.00000 | 0 | 1.00000 | 1.00000 | 1.00000 |
| Random Forest | 1.00000 | 0 | 1.00000 | 1.00000 | 1.00000 |
| Logistic Regression | 0.99970 | 14 | 1.00000 | 0.99930 | 0.99965 |
| SVM | 0.99968 | 15 | 1.00000 | 0.99925 | 0.99963 |
| KNN | 0.99877 | 58 | 0.99915 | 0.99795 | 0.99855 |
| **Majority vote (5 models)** | **0.99991** | **4** | **1.00000** | **0.99980** | **0.99990** |
| Majority-class baseline | 0.57385 | 20,028 | 0.00000 | 0.00000 | 0.00000 |

Majority-vote confusion matrix (rows = true phishing/legitimate, columns = predicted): `[[20024, 4], [0, 26970]]`.

> **Ablation without `URLSimilarityIndex`:** retraining on the same split without that feature gives majority-vote
> accuracy 0.99979 (10 errors, phishing F1 0.99975); per model: Random Forest 0.99974, SVM 0.99949,
> Logistic Regression 0.99932, Decision Tree 0.99879, KNN 0.99783. Scores stay near-perfect, so the result is not
> carried by that single feature alone, but this is still one public dataset and one split — not evidence of
> production performance on unseen phishing sites.

Prediction time for the whole test set differs a lot in the rerun environment: about 0.01 s for Logistic
Regression, 23 s for SVM and about 3.6 minutes for KNN (brute-force cosine distance on ~188k training rows).

## Approach

1. **Cleaning:** drop the identifier and text columns (`FILENAME`, `URL`, `Domain`, `Title`) and the duplicated rows.
2. **EDA:** class balance, feature distributions, IQR outlier counts.
3. **Split:** stratified 80% train / 20% test with a fixed `random_state`, so every model sees the same rows and class proportions are preserved.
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
│   └── 01_eda_and_modeling.ipynb   # EDA, the five models and the ensemble (outputs cleared; see its status note)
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
uv run phishing-train --ablation          # full run + retrain without URLSimilarityIndex (slowest)
```

`phishing-train` trains the five models, prints each score, applies the majority vote and saves
`models/phishing_models.joblib` and `reports/metrics.json`. With `--ablation` it additionally retrains the same
models on the same split without `URLSimilarityIndex` and stores those scores under
`ablation_without_URLSimilarityIndex` in `reports/metrics.json` (the ablation models are not saved).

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
  the total importance; the ablation above shows accuracy stays high without it, but the models mostly agree and the
  differences between them are a handful of rows out of 46,998.
* All models use a fixed `random_state` where the estimator supports one, and the split is stratified.
* Results come from a single stratified 80/20 split, not from cross-validation or an external dataset.
* Cleaning removes exact duplicate rows only. Near-duplicates — rows that are not identical but describe very
  similar pages/URLs — can still land on both sides of the split, so the test set is not guaranteed to be
  independent of the training set in that stronger sense; this can inflate the scores.
* The numbers above and in `reports/metrics.json` were produced by running the corrected pipeline in checkpoint
  stages (preprocessing/split, then models in batches), with a dense version of the preprocessed matrix used for
  some models, rather than by one uninterrupted `phishing-train --ablation` invocation. A fresh end-to-end run
  should land on the same split and near-identical scores, but exact timings will differ and last-digit
  differences are possible; treat `reports/metrics.json` as the record of the reported run.

## Ideas for improvement

* Add cross-validation and an external/time-separated test set.
* Soft voting or stacking (using predicted probabilities) instead of a hard majority vote.
* Tune the hyperparameters; only Random Forest and KNN are set explicitly, the others use the defaults.
* KNN is by far the slowest model and the least accurate; an approximate nearest-neighbor search, or dropping it from
  the vote (use `--models` with 3 models), would speed things up.

## License

MIT, see [LICENSE](LICENSE).
