"""Scaling and encoding (same transformer as the notebook)."""

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_preprocessor(X_train) -> ColumnTransformer:
    numerical_features = X_train.select_dtypes(include="number").columns
    categorical_features = X_train.select_dtypes(include=["object", "str", "category"]).columns

    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numerical_features),
            ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=10), categorical_features),
        ]
    )
