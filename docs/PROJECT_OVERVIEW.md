# MP192 – Wheat Yield per Acre (Kochi)

## 1. Project Introduction

This project focuses on predicting wheat yield per acre for Kochi Kisan Producer Company.

The main objective is to predict `yield_qtl_per_acre` using machine learning. These predictions help the company plan truck bookings and storage requirements before the harvest season.

The project follows an MLOps workflow to manage data validation, model training, monitoring, retraining, and deployment.

## 2. Project Structure

The repository contains the following major components:

| Component | Description |
|---|---|
| `src/mp192/` | Core machine learning pipeline |
| `data/raw/` | Raw datasets |
| `models/` | Saved machine learning models |
| `predictions/` | Prediction outputs |
| `reports/` | Project findings and reports |
| `tests/` | Automated testing |
| `app/` | FastAPI prediction service |
| `k8s/` | Kubernetes deployment configurations |
| `.github/workflows/` | Continuous integration workflow |
| `params.yaml` | Project configuration and parameters |
| `Dockerfile` | Docker container configuration |

## 3. MLOps Workflow

The project consists of the following stages:

1. **Data Validation:** Identifies problems and inconsistencies in the dataset.
2. **Data Cleaning:** Handles duplicate records, data leakage, unit inconsistencies, and stuck sensor values.
3. **Model Training:** Trains machine learning models using Scikit-learn.
4. **Experiment Tracking:** Uses MLflow to track experiments and model versions.
5. **Model Monitoring:** Uses PSI to monitor data drift and MAE to evaluate prediction errors.
6. **Model Retraining:** Trains an updated model using additional data.
7. **Model Evaluation:** Compares model performance before promoting an updated model.
8. **Prediction:** Generates predictions using the selected model.
9. **Deployment:** Provides a prediction service using FastAPI.

## 4. Model Monitoring

### Population Stability Index (PSI)

PSI measures changes in the distribution of incoming data compared with the original training data.

### Mean Absolute Error (MAE)

MAE measures the average absolute difference between actual values and predicted values.

These metrics help monitor data drift and model performance.

## 5. API and Deployment

The project provides a
