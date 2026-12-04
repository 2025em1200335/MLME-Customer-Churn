# MLME-Customer-Churn

End-to-End Customer Churn Prediction – Machine Learning Model Engineering

## Project Overview

This project develops an end-to-end machine learning system to predict customer churn using the IBM Telco Customer Churn dataset.

It covers data analysis, preprocessing, model development, evaluation, deployment, batch inference, performance benchmarking, robustness testing, and data drift monitoring.

## Dataset

- Dataset: IBM Telco Customer Churn
- Total records: 7,043
- Input features: 20
- Target variable: `Churn`

## Models Evaluated

1. Logistic Regression
2. Hist Gradient Boosting
3. Random Forest
4. Dummy Classifier (Baseline)

Logistic Regression was selected based on validation Average Precision.

## Model Performance

| Metric | Default Threshold | Tuned Threshold |
|---|---:|---:|
| Accuracy | 74.74% | 76.25% |
| Precision | 51.65% | 53.85% |
| Recall | 77.94% | 74.73% |
| F1-Score | 62.13% | 62.59% |
| ROC-AUC | 0.8446 | 0.8446 |
| Average Precision | 0.6586 | 0.6586 |

Selected threshold: approximately 0.540.

## Engineering Components

- Data preprocessing and exploratory data analysis
- Model training and comparison
- Model serialization using Joblib
- REST API development using FastAPI
- Batch inference
- Latency and throughput benchmarking
- Input robustness and monitoring
- Feature drift monitoring using Population Stability Index (PSI)

## Engineering Test Results

**7 out of 7 consolidated engineering checks passed.**

The checks covered API health, valid and invalid prediction requests, unseen categorical inputs, batch inference, synthetic drift experiments, and extreme numeric input monitoring.

Note: The drift experiment uses synthetic data to demonstrate monitoring behaviour. It does not establish actual production drift.

## Technology Stack

- Python
- Pandas and NumPy
- Scikit-learn
- FastAPI
- Joblib
- Google Colab
- Google Drive

## Repository Structure

- `notebooks/` – Complete executed project notebook
- `serving/` – API and batch inference files
- `artifacts/` – Model metadata and generated artifacts
- `reports/` – Evaluation and engineering reports

## How to Run

1. Open the notebook in Google Colab.
2. Mount Google Drive.
3. Place the dataset in the expected directory.
4. Execute the notebook cells sequentially.
5. Review the generated model, reports, and serving components.

## Academic Information

- Programme: MSc in Data Science and Artificial Intelligence
- Institution: BITS Pilani
- Course: Machine Learning Model Engineering

## Disclaimer

This project is developed for academic and educational purposes. Predictions should be validated before use in real-world customer-retention decisions.
