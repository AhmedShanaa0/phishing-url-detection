import numpy as np
import pytest
from synthetic import make_csv

from phishing_detection.data import load_dataset, split
from phishing_detection.ensemble import majority_vote
from phishing_detection.models import make_models
from phishing_detection.preprocessing import build_preprocessor


def test_the_five_models_use_the_notebook_settings():
    models = make_models()
    assert list(models) == ["Decision Tree", "KNN", "Logistic Regression", "Random Forest", "SVM"]
    assert models["KNN"].get_params()["n_neighbors"] == 5
    assert models["KNN"].get_params()["metric"] == "cosine"
    assert models["KNN"].get_params()["algorithm"] == "brute"
    rf = models["Random Forest"].get_params()
    assert (rf["n_estimators"], rf["min_samples_split"], rf["random_state"]) == (500, 5, 21)


def test_make_models_returns_fresh_estimators():
    assert make_models()["SVM"] is not make_models()["SVM"]


def test_preprocessor_scales_numbers_and_encodes_tld(tmp_path):
    path = tmp_path / "d.csv"
    make_csv(path, n=600)
    X_train, X_test, _, _ = split(load_dataset(path))
    prep = build_preprocessor(X_train)
    Xt = prep.fit_transform(X_train)
    assert Xt.shape == (len(X_train), 50 + 7)  # 50 numeric columns + 7 one-hot TLD values
    X_new = X_test.copy()
    X_new["TLD"] = "never-seen"  # unknown categories are ignored, not an error
    assert prep.transform(X_new).shape == (len(X_test), Xt.shape[1])


def test_majority_vote_picks_the_class_with_at_least_three_of_five():
    votes = np.array([[1, 1, 1, 0, 0], [0, 0, 0, 1, 1], [1, 0, 1, 0, 1], [0, 0, 0, 0, 0]])
    assert majority_vote(votes).tolist() == [1, 0, 1, 0]


def test_majority_vote_accepts_a_dict_and_rejects_even_counts():
    assert majority_vote({"a": [1, 0], "b": [1, 0], "c": [0, 0]}).tolist() == [1, 0]
    with pytest.raises(ValueError):
        majority_vote(np.array([[1, 0], [0, 1]]))


def test_models_have_fixed_random_states():
    models = make_models()
    for name in ["Decision Tree", "Logistic Regression", "Random Forest", "SVM"]:
        assert models[name].get_params()["random_state"] == 21
