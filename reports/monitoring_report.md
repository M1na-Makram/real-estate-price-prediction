# MLOps Monitoring Report

- **Generated (UTC)**: `2026-12-23T22:52:01.697269+00:00`
- **Active Model**: **Gradient Boosting** (`v20261223-225038`)
- **Predictions Logged**: 7
- **Observed Actual Sales Logged**: 1
- **Retraining Recommended**: **NO**

## 1. Latency & Prediction Summary
- **Average Latency**: 66.74 ms | **p95 Latency**: 211.25 ms
- **Live Mean Prediction**: 434930.23 USD (Training Baseline: 181004.73 USD)

## 2. Rolling Accuracy (Observed Sales vs. Predictions)
- **Rolling MAE**: 52255.55 USD (Held-Out Test Baseline: 17146.69 USD)
- **Rolling RMSE**: 52255.55 USD

## 3. Input Drift Check (Live vs. Training Baseline)
| Feature | Live Mean | Train Mean | |z-shift| | Outside Train p05-p95 | Drift Flag |
| --- | ---: | ---: | ---: | ---: | --- |
| `GrLivArea` | 3085.71 | 1514.02 | 3.02 | 71.4% | False |
| `LotArea` | 11928.57 | 10460.42 | 0.16 | 0.0% | False |
| `TotalBsmtSF` | 1321.43 | 1058.98 | 0.62 | 0.0% | False |
| `BedroomAbvGr` | 3.57 | 2.86 | 0.85 | 0.0% | False |
| `FullBath` | 2.57 | 1.56 | 1.81 | 71.4% | False |
| `TotRmsAbvGrd` | 8.14 | 6.53 | 0.99 | 0.0% | False |
| `YearBuilt` | 1996.71 | 1970.97 | 0.85 | 0.0% | False |
| `YearRemodAdd` | 2004.0 | 1984.95 | 0.91 | 0.0% | False |
| `OverallQual` | 8.29 | 6.09 | 1.57 | 71.4% | False |
| `GarageCars` | 2.57 | 1.77 | 1.07 | 0.0% | False |
| `Fireplaces` | 1.57 | 0.6 | 1.5 | 0.0% | False |

## 4. Active Alerts
- ✅ No drift, latency, missingness, or accuracy alerts triggered.