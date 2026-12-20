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

    preprocessor = build_preprocessor(X_train)
    X_train_p = preprocessor.fit_transform(X_train)
    X_test_p = preprocessor.transform(X_test)
    log.info("features after preprocessing: %d", X_train_p.shape[1])

    fitted, predictions, results = {}, {}, {}
    for name, model in chosen.items():
        t0 = time.time()
        model.fit(X_train_p, y_train)
        fit_s = time.time() - t0
        t0 = time.time()
        y_hat = model.predict(X_test_p)
        predict_s = time.time() - t0
        fitted[name], predictions[name] = model, y_hat
        results[name] = {**score(y_test, y_hat), "fit_seconds": fit_s, "predict_seconds": predict_s}
        log.info(
            "%-20s accuracy=%.5f errors=%d (fit %.1fs, predict %.1fs)",
            name,
            results[name]["accuracy"],
            results[name]["errors"],
            fit_s,
            predict_s,
        )

    ensemble = majority_vote(predictions)
    results[ENSEMBLE_NAME] = score(y_test, ensemble)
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
        "n_features_after_preprocessing": int(X_train_p.shape[1]),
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
    a = p.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    run(a.data_file, a.output_dir, a.max_rows, a.models, a.seed)
    log.info("Saved models/phishing_models.joblib and reports/metrics.json")


if __name__ == "__main__":
    main()
