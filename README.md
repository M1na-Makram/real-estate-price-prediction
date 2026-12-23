# Real Estate Price Prediction System (Project 4)

A simple, end-to-end ML system that estimates residential property prices (**USD**) from 15 structured features (location, area in **sq ft**, rooms, property type, age, and amenities).

> **Disclaimer**: Estimates come from historical Ames, Iowa sales (2006–2010), not formal appraisals or current transaction prices. Neighborhood price/sq ft averages are computed from **training data only** (no target leakage).

## Quickstart

```powershell
# 1. Run EDA & train models (optional — saved model & reports are already included)
python -m src.eda
python -m src.train

# 2. Launch the Live Web Demo + REST API
uvicorn app.main:app --reload
```

Open **http://127.0.0.1:8000** for the 3-tab demo (**Live Estimator**, **Model & Residual Diagnostics**, **MLOps Monitor**), or **http://127.0.0.1:8000/docs** for Swagger API docs.

```powershell
# 3. Run automated tests & update monitoring report
python -m unittest discover -s tests -v
python -m src.monitor
```

## Simple Project Structure

```text
├── app/
│   ├── main.py              # FastAPI REST API + Web UI server
│   ├── schemas.py           # Pydantic input/output validation
│   └── templates/index.html # 3-tab live demo UI
├── src/
│   ├── config.py            # Paths, features, bounds, units
│   ├── data_prep.py         # Dataset loader & leakage-aware 80/20 split
│   ├── features.py          # Training-only feature engineering + Pipeline
│   ├── eda.py               # EDA script -> reports/eda_report.md + figures
│   ├── train.py             # CV tuning, MLflow tracking, evaluation
│   └── monitor.py           # Drift, latency & rolling MAE monitor
├── tests/                   # 7 unit & API validation tests (all passing)
├── artifacts/               # Saved model_pipeline.joblib & model_metadata.json
├── data/ames_housing.csv    # Cached Ames Housing dataset
├── reports/                 # EDA, evaluation & monitoring reports + charts
├── docs/
│   ├── PROJECT_REPORT.md    # Proposal, data dictionary, MLOps & final report
│   └── presentation.pptx    # Presentation slide deck
└── mlflow.db                # MLflow experiment tracking database
```

## Final Acceptance Checklist

| # | Requirement | Where to Look |
| --- | --- | --- |
| 1 | Dataset source, licence, units & feature definitions | [docs/PROJECT_REPORT.md](docs/PROJECT_REPORT.md) |
| 2 | Train / CV / test split & anti-leakage design | [src/data_prep.py](src/data_prep.py), [src/features.py](src/features.py) |
| 3 | Held-out metrics (MAE, RMSE, R²) & residuals | [reports/evaluation_report.md](reports/evaluation_report.md) |
| 4 | Same preprocessing in training & inference | [artifacts/model_pipeline.joblib](artifacts/model_pipeline.joblib), [tests/test_pipeline.py](tests/test_pipeline.py) |
| 5 | Validated REST API & live web demo | [app/main.py](app/main.py), [tests/test_api.py](tests/test_api.py) |
| 6 | MLflow tracking, monitoring & retraining plan | [mlflow.db](mlflow.db), [src/monitor.py](src/monitor.py), [docs/PROJECT_REPORT.md](docs/PROJECT_REPORT.md) |
| 7 | Final report, slides & live demo | [docs/PROJECT_REPORT.md](docs/PROJECT_REPORT.md), [docs/presentation.pptx](docs/presentation.pptx) |
