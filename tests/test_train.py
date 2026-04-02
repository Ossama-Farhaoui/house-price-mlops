import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from train import train_models


def test_train_models_returns_objects():
    linear_model, rf_model, X_test, y_test = train_models()

    assert linear_model is not None
    assert rf_model is not None
    assert len(X_test) > 0
    assert len(y_test) > 0