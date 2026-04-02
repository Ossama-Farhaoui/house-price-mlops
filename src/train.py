import mlflow
import mlflow.sklearn

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

from preprocess import load_data, split_data


def evaluate(model, X_test, y_test):
    predictions = model.predict(X_test)
    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)
    return mae, rmse, r2


def train_models():
    df = load_data()
    X_train, X_test, y_train, y_test = split_data(df)

    linear_model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", LinearRegression())
    ])

    rf_model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", RandomForestRegressor(n_estimators=100, random_state=42))
    ])

    models = {
        "LinearRegression": linear_model,
        "RandomForest": rf_model,
    }

    for name, model in models.items():
        with mlflow.start_run(run_name=name):
            model.fit(X_train, y_train)

            mae, rmse, r2 = evaluate(model, X_test, y_test)

            mlflow.log_metric("mae", mae)
            mlflow.log_metric("rmse", rmse)
            mlflow.log_metric("r2", r2)

            mlflow.sklearn.log_model(model, name=name)

            print(f"{name} -> RMSE: {rmse:.4f}, R2: {r2:.4f}")

    return linear_model, rf_model, X_test, y_test


if __name__ == "__main__":
    train_models()