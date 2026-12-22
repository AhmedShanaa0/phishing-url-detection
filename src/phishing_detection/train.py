"""Train the five models, combine them by majority vote and save everything.

uv run phishing-train                      # full dataset (KNN and SVM are slow)
uv run phishing-train --max-rows 20000     # quick run on a random subset
uv run phishing-train --models decision_tree logistic_regression random_forest
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import joblib
from sklearn.dummy import DummyClassifier

from .config import CLASS_NAMES, DATA_FILE, ROOT, SEED
from .data import load_dataset, split
from .ensemble import majority_vote
from .metrics import score
from .models import MODEL_NAMES, make_models
from .preprocessing import build_preprocessor

log = logging.getLogger("phishing_detection")
ENSEMBLE_NAME = "Majority vote"


def run(
    data_file: Path,
    output_dir: Path,
    max_rows: int | None = None,
    models: list[str] | None = None,
    seed: int = SEED,
    ablation: bool = False,
) -> dict:
    chosen = make_models()
    if models:
        wanted = {MODEL_NAMES[m] for m in models}
        chosen = {name: est for name, est in chosen.items() if name in wanted}
    if len(chosen) < 3 or len(chosen) % 2 == 0:
        raise ValueError("choose an odd number of models (3 or 5) so the vote has no ties")

    df = load_dataset(data_file)
    if max_rows and max_rows < len(df):
        df = df.sample(max_rows, random_state=seed)
    X_train, X_test, y_train, y_test = split(df, seed)
    log.info("rows: train %d | test %d", len(X_train), len(X_test))

    def evaluate(X_tr, X_te, estimators):
        prep = build_preprocessor(X_tr)
        X_tr_p = prep.fit_transform(X_tr)
        X_te_p = prep.transform(X_te)
        fitted_, predictions_, results_ = {}, {}, {}
        # The baseline gets the same timing fields as every model, so all
        # entries in metrics.json share one schema.
        t0 = time.time()
        baseline = DummyClassifier(strategy="most_frequent").fit(X_tr_p, y_train)
        fit_s = time.time() - t0
        t0 = time.time()
        baseline_pred = baseline.predict(X_te_p)
        predict_s = time.time() - t0
        results_["Majority-class baseline"] = {
            **score(y_test, baseline_pred),
            "fit_seconds": fit_s,
            "predict_seconds": predict_s,
        }
        for name, model in estimators.items():
            t0 = time.time()
            model.fit(X_tr_p, y_train)
            fit_s = time.time() - t0
            t0 = time.time()
            y_hat = model.predict(X_te_p)
            predict_s = time.time() - t0
            fitted_[name], predictions_[name] = model, y_hat
            results_[name] = {**score(y_test, y_hat), "fit_seconds": fit_s, "predict_seconds": predict_s}
            log.info(
                "%-20s accuracy=%.5f errors=%d (fit %.1fs, predict %.1fs)",
                name,
                results_[name]["accuracy"],
                results_[name]["errors"],
                fit_s,
                predict_s,
            )
        results_[ENSEMBLE_NAME] = score(y_test, majority_vote(predictions_))
        return prep, fitted_, results_, X_tr_p.shape[1]

    preprocessor, fitted, results, n_features = evaluate(X_train, X_test, chosen)
    log.info("features after preprocessing: %d", n_features)
    ablation_results = None
    if ablation:
        if "URLSimilarityIndex" not in X_train.columns:
            raise ValueError("ablation requested but URLSimilarityIndex is not in the dataset")
        log.info("Ablation: retraining without URLSimilarityIndex")
        _, _, ablation_results, _ = evaluate(
            X_train.drop(columns=["URLSimilarityIndex"]),
            X_test.drop(columns=["URLSimilarityIndex"]),
            make_models() if not models else {k: v for k, v in make_models().items() if k in chosen},
        )
    log.info(
        "%-20s accuracy=%.5f errors=%d",
        ENSEMBLE_NAME,
        results[ENSEMBLE_NAME]["accuracy"],
        results[ENSEMBLE_NAME]["errors"],
    )

    for sub_dir in ("models", "reports"):
        (output_dir / sub_dir).mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"preprocessor": preprocessor, "models": fitted, "class_names": CLASS_NAMES},
        output_dir / "models" / "phishing_models.joblib",
    )
    metrics = {
        "seed": seed,
        "n_train_rows": int(len(X_train)),
        "n_test_rows": int(len(X_test)),
        "n_features_after_preprocessing": int(n_features),
        "split": "stratified 80/20",
        "ablation_without_URLSimilarityIndex": ablation_results,
        "class_names": {"0": CLASS_NAMES[0], "1": CLASS_NAMES[1]},
        "results": results,
    }
    (output_dir / "reports" / "metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-file", type=Path, default=DATA_FILE, help="PhiUSIIL_Phishing_URL_Dataset.csv")
    p.add_argument("--output-dir", type=Path, default=ROOT, help="models/ and reports/ go here")
    p.add_argument("--max-rows", type=int, default=None, help="use a random subset of the rows (quick run)")
    p.add_argument("--models", nargs="+", choices=sorted(MODEL_NAMES), help="subset of models (odd number)")
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--ablation", action="store_true", help="also retrain without URLSimilarityIndex (slow)")
    a = p.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    run(a.data_file, a.output_dir, a.max_rows, a.models, a.seed, a.ablation)
    log.info("Saved models/phishing_models.joblib and reports/metrics.json")


if __name__ == "__main__":
    main()
