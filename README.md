# MERIDIAN

**Multi-City Explainable Risk Intelligence & Dispatch for Indian Accident Networks**

Final-year BCA project for *Road Accident Severity Prediction and Analysis*. Combines leakage-free severity classification, spatial hotspot clustering, explainable AI, live weather forecasting, and threshold-triggered patrol alerts.

> **Status:** Early development (proposal finalized; dataset audit and pipeline setup in progress).

## What It Will Do

- **Severity Prediction:** Benchmark class-balanced Random Forest and XGBoost classifiers on pre-crash features using Macro-F1 across `Slight`, `Serious`, and `Fatal` classes.
- **Hotspot Clustering:** Group GPS coordinates with Haversine DBSCAN to isolate recurring black spots from isolated noise.
- **Explainability & GIS:** Use SHAP (`TreeExplainer`) with OpenStreetMap Overpass tags to surface local risk factors (such as lighting and road type).
- **Live Risk & Alerts:** Pull real-time weather from Open-Meteo and dispatch Telegram or email patrol alerts when forecasted severe risk crosses a configurable threshold.

## Planned Structure

```text
meridian/
├── data/                    # Kaggle CSV & cleaned_crashes.csv (untracked)
├── models/                  # severity_model.joblib & metrics.json
├── templates/
│   └── index.html           # Leaflet.js & Chart.js console
├── train_severity.py        # Step 1: Preprocessing, training & evaluation
├── hotspots_xai.py          # Step 2: Haversine DBSCAN, SHAP & OSM enrichment
├── live_forecaster.py       # Step 3: Live Open-Meteo scoring & alert dispatch
└── app.py                   # Step 4: Flask REST API
```

## Stack

Python 3.10+ · Pandas · NumPy · Scikit-learn · XGBoost · SHAP · Flask · SQLite3 · Leaflet.js · Chart.js · Open-Meteo API · OpenStreetMap Overpass API · Telegram Bot API

## Dataset

Uses the [Indian Road Accident Dataset (2022–2025)](https://www.kaggle.com/datasets/sehaj1104/indian-road-accident-dataset-20222025) from Kaggle. Download the CSV and place it inside `data/` before running the training script.
