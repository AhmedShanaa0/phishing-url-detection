"""Loading, cleaning and splitting (same steps as the notebook)."""

import pandas as pd
from sklearn.model_selection import train_test_split

from .config import DROP_COLUMNS, SEED, TARGET, TEST_SIZE


def load_dataset(path) -> pd.DataFrame:
    """Read the CSV, drop the identifier/text columns and remove duplicated rows."""
    df = pd.read_csv(path)
    df = df.drop(columns=DROP_COLUMNS)
    df = df.drop_duplicates()
    return df


def split(df: pd.DataFrame, seed: int = SEED):
    """Stratified 80/20 split with a fixed seed, so every model sees exactly the same rows."""
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    return train_test_split(X, y, random_state=seed, test_size=TEST_SIZE, stratify=y)
