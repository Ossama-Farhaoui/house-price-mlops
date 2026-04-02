# 🏠 House Price Prediction - MLOps Project

## 📌 Overview
This project predicts house prices using machine learning and demonstrates a complete MLOps pipeline including experiment tracking, orchestration, testing, CI/CD, and deployment.

---

## 🚀 Features
- Data preprocessing and feature engineering
- Model training (Linear Regression, Random Forest)
- Experiment tracking with MLflow
- Pipeline orchestration with Airflow
- Unit testing with pytest
- CI/CD with GitHub Actions
- Deployment via FastAPI

---

## 🧠 Models
- Linear Regression
- Random Forest (Best Model)

---

## 📊 Results

| Model | RMSE | R² |
|------|------|----|
| Linear Regression | 0.74 | 0.57 |
| Random Forest | 0.50 | 0.80 |

---

## 🧱 Project Structure

```
house-price-mlops/
│
├── app/ # FastAPI API
├── dags/ # Airflow pipeline
├── src/ # ML code
├── tests/ # Unit tests
├── requirements.txt
└── README.md
```
---

## ⚙️ Installation

```bash
pip install -r requirements.txt

```
---

## ▶️ Run MLflow

```bash
mlflow ui
```
## ▶️ Run API
```bash
uvicorn app.main:app --reload
```
## 🧪 Run Tests
```bash
pytest
```
## 🔁 CI/CD

GitHub Actions automatically runs tests on each push.

## 🔄 Pipeline (Airflow)

Pipeline tasks:
load_data
train_model
evaluate_model

---

## 🎯 Conclusion

This project demonstrates a complete MLOps pipeline from data preprocessing to model deployment, ensuring reproducibility, automation, and scalability.

---

## 👨‍💻 Author

Farhaoui Ossama