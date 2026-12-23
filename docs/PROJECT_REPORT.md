# Real Estate Price Prediction System — Project Report

> This single consolidated document covers the **Project Proposal**, **Data Dictionary & Licence**, **MLOps Policy**, and **Final Report** for Project 4.

---

## Part 1 · Project Proposal

### Problem Definition
Estimating residential property market prices is noisy and sensitive to location, living area, property type, age, and amenities. This project builds a transparent, leakage-free machine learning service that predicts a home's sale price in **USD** from 15 structured property attributes (area in **sq ft**), returns a calibrated 80% uncertainty range, and provides both a validated REST API and a browser estimation form.

### Scope & Important Caveats
- **Target**: Historical sale price (`SalePrice`, USD) in Ames, Iowa (2006–2010).
- **Non-appraisal notice**: Outputs are statistical estimates from historical transactions, **not** formal appraisals or current-year market prices.
- **Anti-leakage guarantee**: Target-derived features (such as neighborhood average price per sq ft) are computed **exclusively inside training folds** via `PropertyFeatureEngineer`, never from a row's own price or test data.

### Data & Model Plan
- **Dataset**: Ames Housing (`house_prices` on OpenML; Dean De Cock, 2011), 1,460 residential sales across 25 neighborhoods.
- **Models**: Median Baseline (`DummyRegressor`), Linear Regression, Ridge, Lasso, Random Forest, and Gradient Boosting (`GradientBoostingRegressor`).
- **Metrics**: Primary selection by 5-fold CV **MAE (USD)** and **RMSE (USD)**, alongside **R²**, permutation importance, and residual breakdowns by price band, building type, sale year, and neighborhood.

---

## Part 2 · Data Dictionary, Licence & Preprocessing

### Dataset Source & Usage Notes
- **Name**: Ames Housing Dataset (`house_prices` via OpenML / `sklearn.datasets.fetch_openml`).
- **Author / Source**: Dean De Cock (Truman State University, *Journal of Statistics Education*, 2011), compiled from public Ames City Assessor residential sales records (2006–2010).
- **Permitted Use / Licence**: Publicly released for educational, research, and benchmarking use.
- **Raw Size**: 1,460 rows × 81 columns (0 exact duplicate rows).
- **Target**: `SalePrice` — USD (`$34,900`–`$755,000`, median `$163,000`, mean `$180,921`).
- **Area Units**: Square feet (`sq ft`).

### Selected Input Features (15 Structured Features)

| Feature | Category | Type | Units / Values | API Bounds | Description |
| --- | --- | --- | --- | --- | --- |
| `Neighborhood` | Location | Categorical | 25 Ames codes | Enum (25) | Physical location within Ames, IA |
| `BldgType` | Property Type | Categorical | `1Fam`, `2fmCon`, `Duplex`, `TwnhsE`, `Twnhs` | Enum (5) | Type of dwelling |
| `HouseStyle` | Property Type | Categorical | `1Story`, `1.5Fin`, `1.5Unf`, `2Story`, `2.5Fin`, `2.5Unf`, `SFoyer`, `SLvl` | Enum (8) | Style / stories |
| `GrLivArea` | Area | Numeric | `sq ft` | 200 – 10,000 | Above-grade living area |
| `LotArea` | Area | Numeric | `sq ft` | 500 – 250,000 | Lot size |
| `TotalBsmtSF` | Area | Numeric | `sq ft` | 0 – 7,000 | Total basement area (`0` if none) |
| `BedroomAbvGr` | Rooms | Integer | count | 0 – 12 | Bedrooms above grade |
| `FullBath` | Rooms | Integer | count | 0 – 6 | Full bathrooms above grade |
| `TotRmsAbvGrd` | Rooms | Integer | count | 1 – 20 | Total rooms above grade (excl. baths) |
| `YearBuilt` | Age | Integer | year | 1850 – 2026 | Original construction year |
| `YearRemodAdd` | Age | Integer | year | 1950 – 2026 | Remodel year (`>= YearBuilt`) |
| `OverallQual` | Quality | Integer | 1–10 scale | 1 – 10 | Overall material & finish quality |
| `GarageCars` | Amenities | Integer | cars | 0 – 6 | Garage capacity |
| `Fireplaces` | Amenities | Integer | count | 0 – 5 | Number of fireplaces |
| `CentralAir` | Amenities | Categorical | `Y`, `N` | Enum (`Y`, `N`) | Central air conditioning |

### Preprocessing & Anti-Leakage Pipeline (`src/features.py`)
All transformations live inside a single saved `sklearn.pipeline.Pipeline` so **identical steps run in CV, training, and inference**:
1. Engineered features: `TotalSF`, `PropertyAge`, `YearsSinceRemod`, `HasBasement`, and `NeighborhoodTrainAvgPPSF` (Bayesian-smoothed neighborhood mean `SalePrice / GrLivArea`, fitted **only on `(X_train, y_train)`** during `.fit()`).
2. Numeric features: `SimpleImputer(strategy="median")` → `StandardScaler()`.
3. Categorical features: `SimpleImputer(strategy="most_frequent")` → `OneHotEncoder(handle_unknown="ignore")`.
4. Target transform: `TransformedTargetRegressor(func=np.log1p, inverse_func=np.expm1)`.
5. Split: 80% Train (`n=1,167` after removing 1 documented training-only partial-sale anomaly `GrLivArea > 4000 & SalePrice < 300000`) / 20% Held-out Test (`n=292`), stratified by 5 `SalePrice` quantile bins.

---

## Part 3 · Final Evaluation & Residual Analysis

### Candidate Model Comparison (5-Fold CV Inside Training Only)

| Model | 5-Fold CV MAE | 5-Fold CV RMSE | CV R² | Test MAE | Test RMSE | Test R² |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Gradient Boosting (Winner)** | **$17,176** | $26,171 | 0.895 | **$17,147** | **$38,124** | **0.675** |
| Ridge Regression (`alpha=5.0`) | $17,289 | $25,527 | 0.899 | $21,450 | $105,183 | -1.471 |
| Linear Regression | $17,348 | $25,679 | 0.898 | $21,541 | $105,353 | -1.479 |
| Lasso Regression (`alpha=0.0005`) | $17,404 | $25,612 | 0.898 | $21,331 | $103,100 | -1.374 |
| Random Forest | $18,311 | $27,399 | 0.885 | $17,909 | $36,339 | 0.705 |
| Baseline (Median) | $56,850 | $84,329 | -0.061 | $51,021 | $68,081 | -0.035 |

- **Excluding 1 documented partial-sale test anomaly (`Id 1299`: 5,642 sq ft, `$160,000`, `n=291`)**: Gradient Boosting achieves **MAE = `$15,351`**, **RMSE = `$21,378`**, **R² = `0.898`**.
- **80% Conformal Interval** (OOF relative residual quantiles `[-13.6%, +15.3%]`): **80.5% empirical test coverage**.
- **Top Drivers (Permutation MAE Increase)**: `GrLivArea` (`$13,270`), `OverallQual` (`$11,229`), `TotalBsmtSF` (`$6,978`), `YearRemodAdd` (`$2,473`), `Neighborhood` (`$2,416`).
- **Residuals**: Mid-range & high-count neighborhoods (`NAmes` MAE `$11,133`, `CollgCr` MAE `$14,551`, `Sawyer` MAE `$7,027`) and `Twnhs` (`$5,608`) perform tightly; sparse neighborhoods (`Blmngtn`, `IDOTRR`, `Veenker`) and `>$300k` homes (`$24,453` MAE) show wider variance.

See full generated tables & charts in [../reports/eda_report.md](../reports/eda_report.md) and [../reports/evaluation_report.md](../reports/evaluation_report.md).

---

## Part 4 · MLOps Policy (Tracking, Monitoring, Retraining & Rollback)

- **Tracking & Versioning**: MLflow SQLite backend (`mlflow.db`) + artifacts (`mlruns/`), exported as `artifacts/model_pipeline.joblib` and `artifacts/model_metadata.json` (`v20261223-211413`).
- **Live Monitoring** (`src/monitor.py` & `GET /monitor`): Logs requests to `logs/predictions.jsonl` and observed sales to `logs/feedback.jsonl`.
  - Input drift alert: `|z-shift| > 1.0` or out-of-`[p05, p95]` rate `> 25%` (`n >= 10`)
  - Missing-value alert: `> 5%`
  - Latency alert: `p95 > 250 ms`
  - Accuracy alert: rolling MAE `> 1.25 ×` test baseline (`>$21,434`, `n >= 10`)
- **Retraining, Approval & Rollback**:
  1. Retrain quarterly or when `retraining_recommended = true` by merging verified sales and running `python -m src.train`.
  2. Promote only after human review confirms lower validation MAE/RMSE and all `tests/` pass.
  3. Roll back to the prior MLflow-tracked `model_pipeline.joblib` + `model_metadata.json` if latency or early feedback MAE regresses.

---

## Part 5 · Limitations & Future Work
- **Dataset Limits**: 1,460 sales from one US city (Ames, IA); some categories (`2fmCon`, `Blueste`, `NPkVill`) are sparse.
- **Market-Time Effects**: Covers 2006–2010 only (median dipped from `$167k` in 2007 to `$155k` in 2010). Outputs must not be treated as current transaction prices.
- **Future Work**: Recent local data with `m²`/`sq ft` normalization, GIS/transit features, adaptive conformal intervals, and per-prediction SHAP explanations.
