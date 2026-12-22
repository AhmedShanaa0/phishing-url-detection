"""Unit tests for score(): phishing (0) is the positive class."""

import numpy as np
import pytest

from phishing_detection.metrics import score


def test_confusion_matrix_rows_are_true_phishing_then_legitimate():
    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1, 1])
    y_pred = np.array([0, 0, 1, 1, 0, 1, 1, 1, 1])
    result = score(y_true, y_pred)
    # [[true phishing -> phishing, true phishing -> legitimate],
    #  [true legitimate -> phishing, true legitimate -> legitimate]]
    assert result["confusion_matrix"] == [[2, 2], [1, 4]]
    assert result["errors"] == 3  # off-diagonal total
    assert result["accuracy"] == 6 / 9


def test_phishing_precision_recall_f1_use_class_zero_as_positive():
    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1, 1])
    y_pred = np.array([0, 0, 1, 1, 0, 1, 1, 1, 1])
    result = score(y_true, y_pred)
    assert result["phishing_precision"] == 2 / 3  # of predicted phishing, 2 of 3 are phishing
    assert result["phishing_recall"] == 2 / 4  # of true phishing, 2 of 4 are caught
    assert result["phishing_f1"] == pytest.approx(2 * (2 / 3) * (1 / 2) / ((2 / 3) + (1 / 2)))


def test_perfect_and_majority_only_predictions():
    y_true = np.array([0, 0, 1, 1, 1])
    perfect = score(y_true, y_true)
    assert perfect["confusion_matrix"] == [[2, 0], [0, 3]]
    assert perfect["errors"] == 0
    assert perfect["phishing_f1"] == 1.0

    # Predicting only the majority class: no phishing is ever caught and
    # precision is defined as 0.0 (zero_division=0), not NaN or an error.
    majority_only = score(y_true, np.ones_like(y_true))
    assert majority_only["confusion_matrix"] == [[0, 2], [0, 3]]
    assert majority_only["accuracy"] == 3 / 5
    assert majority_only["phishing_precision"] == 0.0
    assert majority_only["phishing_recall"] == 0.0
    assert majority_only["phishing_f1"] == 0.0
