from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

from train import train_models


def evaluate_model(model, X_test, y_test, model_name="Model"):
    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)

    print(f"--- {model_name} ---")
    print(f"MAE  : {mae:.4f}")
    print(f"RMSE : {rmse:.4f}")
    print(f"R2   : {r2:.4f}")
    print()

    return {
        "mae": mae,
        "rmse": rmse,
        "r2": r2
    }


if __name__ == "__main__":
    linear_model, rf_model, X_test, y_test = train_models()

    evaluate_model(linear_model, X_test, y_test, "Linear Regression")
    evaluate_model(rf_model, X_test, y_test, "Random Forest")