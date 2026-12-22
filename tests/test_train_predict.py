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
        "Majority-class baseline",
    }
    for name, r in metrics["results"].items():
        assert (
            (0.8 < r["accuracy"] <= 1.0) if name != "Majority-class baseline" else (0 < r["accuracy"] < 0.8)
        ), name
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


def test_metrics_schema_is_uniform_including_baseline_timing(trained):
    metrics = json.loads((trained / "reports" / "metrics.json").read_text())
    assert metrics["split"] == "stratified 80/20"
    assert metrics["ablation_without_URLSimilarityIndex"] is None
    for name, r in metrics["results"].items():
        cm = r["confusion_matrix"]
        assert sum(sum(row) for row in cm) == metrics["n_test_rows"], name
        assert r["errors"] == cm[0][1] + cm[1][0], name
        if name != "Majority vote":  # every fitted estimator, baseline included, is timed
            assert r["fit_seconds"] >= 0 and r["predict_seconds"] >= 0, name
    baseline = metrics["results"]["Majority-class baseline"]
    # The baseline predicts only the majority class, so it never catches phishing.
    assert baseline["confusion_matrix"][0][0] == 0
    assert baseline["confusion_matrix"][1][0] == 0
    assert baseline["phishing_recall"] == 0.0
    assert baseline["errors"] == baseline["confusion_matrix"][0][1]


def test_ablation_retrains_without_url_similarity_index(tmp_path):
    make_csv(tmp_path / "d.csv", n=900)
    train_main(
        [
            "--data-file",
            str(tmp_path / "d.csv"),
            "--output-dir",
            str(tmp_path),
            "--models",
            "decision_tree",
            "logistic_regression",
            "random_forest",
            "--ablation",
        ]
    )
    metrics = json.loads((tmp_path / "reports" / "metrics.json").read_text())
    ablation = metrics["ablation_without_URLSimilarityIndex"]
    assert set(ablation) == {
        "Majority-class baseline",
        "Decision Tree",
        "Logistic Regression",
        "Random Forest",
        "Majority vote",
    }
    # Same split as the main run: identical test size and baseline outcome.
    assert (
        ablation["Majority-class baseline"]["confusion_matrix"]
        == (metrics["results"]["Majority-class baseline"]["confusion_matrix"])
    )
    for name, r in ablation.items():
        assert 0 < r["accuracy"] <= 1.0, name
        assert sum(sum(row) for row in r["confusion_matrix"]) == metrics["n_test_rows"], name
        if name != "Majority vote":
            assert "fit_seconds" in r and "predict_seconds" in r, name


def test_ablation_without_the_feature_column_is_rejected(tmp_path):
    frame = make_frame(400).drop(columns=["URLSimilarityIndex"])
    frame.to_csv(tmp_path / "d.csv", index=False)
    with pytest.raises(ValueError, match="URLSimilarityIndex"):
        train_main(
            [
                "--data-file",
                str(tmp_path / "d.csv"),
                "--output-dir",
                str(tmp_path),
                "--models",
                "decision_tree",
                "logistic_regression",
                "random_forest",
                "--ablation",
            ]
        )
