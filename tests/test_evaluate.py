import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from train import train_models
from evaluate import evaluate_model


def test_evaluate_model_returns_metrics():
    linear_model, rf_model, X_test, y_test = train_models()

    results = evaluate_model(linear_model, X_test, y_test, "Linear Regression")

    assert "mae" in results
    assert "rmse" in results
    assert "r2" in results

    assert results["mae"] >= 0
    assert results["rmse"] >= 0
    assert -1 <= results["r2"] <= 1