from fastapi import FastAPI
import joblib
import numpy as np

app = FastAPI()

# Charger le modèle Random Forest
model = joblib.load("src/rf_model.pkl")


@app.get("/")
def home():
    return {"message": "API House Price Prediction is running"}


@app.post("/predict")
def predict(data: dict):
    """
    Exemple input JSON :
    {
        "features": [8.3252, 41.0, 6.98, 1.02, 322.0, 2.55, 37.88, -122.23]
    }
    """

    features = np.array(data["features"]).reshape(1, -1)
    prediction = model.predict(features)

    return {"predicted_price": float(prediction[0])}