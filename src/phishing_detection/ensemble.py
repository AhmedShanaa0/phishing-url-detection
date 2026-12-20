"""Majority vote over the predictions of several binary classifiers."""

import numpy as np


def majority_vote(predictions) -> np.ndarray:
    """Final label = the class chosen by more than half of the models.

    `predictions` is a dict (model name -> 0/1 predictions) or an array of shape (n_rows, n_models).
    An odd number of voters is required, so there can be no ties.
    """
    if isinstance(predictions, dict):
        predictions = np.column_stack(list(predictions.values()))
    votes = np.asarray(predictions)
    n_models = votes.shape[1]
    if n_models % 2 == 0:
        raise ValueError(f"an odd number of models is required to avoid ties, got {n_models}")
    return (votes.sum(axis=1) > n_models / 2).astype(int)
