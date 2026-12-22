"""The five classifiers, with the hyperparameters used in the notebooks."""

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from .config import SEED

# short name used on the command line -> display name
MODEL_NAMES = {
    "decision_tree": "Decision Tree",
    "knn": "KNN",
    "logistic_regression": "Logistic Regression",
    "random_forest": "Random Forest",
    "svm": "SVM",
}


def make_models() -> dict:
    """Fresh, unfitted models (display name -> estimator), in the notebook order."""
    return {
        "Decision Tree": DecisionTreeClassifier(random_state=SEED),
        "KNN": KNeighborsClassifier(
            n_neighbors=5,
            algorithm="brute",
            metric="cosine",
            n_jobs=-1,
        ),
        "Logistic Regression": LogisticRegression(random_state=SEED, max_iter=1000),
        "Random Forest": RandomForestClassifier(
            n_estimators=500,
            min_samples_split=5,
            random_state=SEED,
        ),
        "SVM": SVC(random_state=SEED),
    }
