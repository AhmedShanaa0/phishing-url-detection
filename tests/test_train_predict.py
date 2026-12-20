import json

import joblib
import pandas as pd
import pytest
from synthetic import make_csv, make_frame

from phishing_detection.predict import main as predict_main
from phishing_detection.predict import predict_frame
from phishing_detection.train import main as train_main


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    root = tmp_path_factory.mktemp("run")
    make_csv(root / "data.csv", n=1500)
    train_main(["--data-file", str(root / "data.csv"), "--output-dir", str(root)])
    return root


def test_train_saves_models_and_metrics(trained):
    metrics = json.loads((trained / "reports" / "metrics.json").read_text())
    assert set(metrics["results"]) == {
        "Decision Tree",
        "KNN",
        "Logistic Regression",
        "Random Forest",
        "SVM",
        "Majority vote",
    }
    for name, r in metrics["results"].items():
        assert 0.8 < r["accuracy"] <= 1.0, name
        assert r["errors"] >= 0
    assert metrics["class_names"] == {"0": "Phishing", "1": "Legitimate"}
    assert (trained / "models" / "phishing_models.joblib").exists()


def test_predict_frame_has_one_column_per_model_and_a_vote(trained):
    bundle = joblib.load(trained / "models" / "phishing_models.joblib")
    new = make_frame(40, seed=9)
    out = predict_frame(bundle, new)
    assert len(out) == 40
    assert {"Decision Tree", "KNN", "Logistic Regression", "Random Forest", "SVM"} <= set(out.columns)
    assert set(out["prediction"]) <= {0, 1}
    assert set(out["prediction_label"]) <= {"Phishing", "Legitimate"}
    # the vote really is the majority of the five columns
    five = out[["Decision Tree", "KNN", "Logistic Regression", "Random Forest", "SVM"]]
    assert (out["prediction"] == (five.sum(axis=1) >= 3).astype(int)).all()


def test_predict_cli_writes_a_csv(trained, tmp_path, capsys):
    make_frame(25, seed=4).drop(columns=["label"]).to_csv(tmp_path / "new.csv", index=False)
    predict_main(
        [
            str(tmp_path / "new.csv"),
            "-o",
            str(tmp_path / "out.csv"),
            "--bundle",
            str(trained / "models" / "phishing_models.joblib"),
        ]
    )
    out = pd.read_csv(tmp_path / "out.csv")
    assert len(out) == 25 and "prediction_label" in out.columns


def test_even_number_of_models_is_rejected(tmp_path):
    make_csv(tmp_path / "d.csv", n=400)
    with pytest.raises(ValueError):
        train_main(
            [
                "--data-file",
                str(tmp_path / "d.csv"),
                "--output-dir",
                str(tmp_path),
                "--models",
                "decision_tree",
                "knn",
            ]
        )
