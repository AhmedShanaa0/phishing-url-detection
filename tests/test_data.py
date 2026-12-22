from synthetic import CATEGORICAL, NUMERIC, TEXT_COLUMNS, make_csv

from phishing_detection.data import load_dataset, split


def test_loader_drops_text_columns_and_duplicates(tmp_path):
    path = tmp_path / "data.csv"
    original = make_csv(path, n=500)
    df = load_dataset(path)
    assert not set(TEXT_COLUMNS) & set(df.columns)
    assert len(df) == len(original)  # the 15 appended duplicates are gone
    assert set(df.columns) == set(NUMERIC) | set(CATEGORICAL) | {"label"}


def test_split_is_80_20_and_reproducible(tmp_path):
    path = tmp_path / "data.csv"
    make_csv(path, n=500)
    df = load_dataset(path)
    X_train, X_test, y_train, y_test = split(df)
    assert len(X_train) + len(X_test) == len(df)
    assert abs(len(X_test) / len(df) - 0.2) < 0.01
    assert "label" not in X_train.columns
    X_train2, X_test2, _, _ = split(df)
    assert X_train.index.equals(X_train2.index) and X_test.index.equals(X_test2.index)
    assert not set(X_train.index) & set(X_test.index)


def test_split_is_stratified(tmp_path):
    path = tmp_path / "data.csv"
    make_csv(path, n=1000)
    df = load_dataset(path)
    _, _, y_train, y_test = split(df)
    overall = df["label"].mean()
    # Stratification preserves the class proportion on both sides (within
    # rounding to whole rows), unlike a plain random split.
    assert abs(y_train.mean() - overall) < 0.01
    assert abs(y_test.mean() - overall) < 0.01
    assert set(y_train.unique()) == {0, 1} and set(y_test.unique()) == {0, 1}
    # Exact stratified counts: each class contributes 20% of its rows to test.
    for label in (0, 1):
        n_class = int((df["label"] == label).sum())
        assert abs(int((y_test == label).sum()) - 0.2 * n_class) <= 1
