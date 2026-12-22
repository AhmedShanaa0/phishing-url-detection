"""Scores used to compare the models (phishing = class 0 is the positive class)."""

from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score


def score(y_true, y_pred) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "errors": int((y_true != y_pred).sum()),
        "phishing_precision": float(precision_score(y_true, y_pred, pos_label=0, zero_division=0)),
        "phishing_recall": float(recall_score(y_true, y_pred, pos_label=0, zero_division=0)),
        "phishing_f1": float(f1_score(y_true, y_pred, pos_label=0, zero_division=0)),
        # Rows are true [phishing, legitimate]; columns are predicted [phishing, legitimate].
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).astype(int).tolist(),
    }
