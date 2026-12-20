"""Classify new websites with the saved models: every model votes, the majority wins.

    uv run phishing-predict new_sites.csv                  # writes predictions.csv
    uv run phishing-predict new_sites.csv -o out.csv

The CSV needs the same feature columns as the training data (the identifier/text columns and the
`label` column are ignored if present).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd

from .config import DROP_COLUMNS, ROOT, TARGET
from .ensemble import majority_vote


def predict_frame(bundle: dict, df: pd.DataFrame) -> pd.DataFrame:
    """One column per model, plus the majority-vote `prediction` and its `prediction_label`."""
    X = df.drop(columns=DROP_COLUMNS + [TARGET], errors="ignore")
    X_p = bundle["preprocessor"].transform(X)
    votes = {name: model.predict(X_p) for name, model in bundle["models"].items()}
    out = pd.DataFrame(votes, index=df.index)
    out["prediction"] = majority_vote(votes)
    out["prediction_label"] = out["prediction"].map(dict(enumerate(bundle["class_names"])))
    return out


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("input", type=Path, help="CSV with the feature columns")
    p.add_argument("-o", "--output", type=Path, default=Path("predictions.csv"))
    p.add_argument("--bundle", type=Path, default=ROOT / "models" / "phishing_models.joblib")
    a = p.parse_args(argv)

    bundle = joblib.load(a.bundle)
    result = predict_frame(bundle, pd.read_csv(a.input))
    result.to_csv(a.output, index=False)
    print(result["prediction_label"].value_counts().to_string())
    print(f"Saved {len(result)} predictions to {a.output}")


if __name__ == "__main__":
    main()
