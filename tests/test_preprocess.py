import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from preprocess import load_data, split_data


def test_load_data_not_empty():
    df = load_data()
    assert df is not None
    assert not df.empty


def test_target_column_exists():
    df = load_data()
    assert "MedHouseVal" in df.columns


def test_split_data_shapes():
    df = load_data()
    X_train, X_test, y_train, y_test = split_data(df)

    assert len(X_train) > 0
    assert len(X_test) > 0
    assert len(y_train) > 0
    assert len(y_test) > 0