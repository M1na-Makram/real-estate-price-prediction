# Exploratory Data Analysis (EDA) Report

## 1. Dataset Overview
- **Dataset**: Ames Housing (`house_prices` on OpenML / Dean De Cock, 2011)
- **Shape**: 1,460 rows × 81 columns
- **Target**: `SalePrice` in **USD**
- **Area Units**: Square feet (`sq ft`)
- **Exact Duplicate Rows**: 0
- **Missing Values in Selected 15 Model Features**: 0 missing cells

## 2. Target Price (`SalePrice`) Summary
| Statistic | Value |
| --- | --- |
| Count | 1460 |
| Mean (USD) | $180,921 |
| Median (USD) | $163,000 |
| Std Dev (USD) | $79,443 |
| Min (USD) | $34,900 |
| 25th Pct (USD) | $129,975 |
| 75th Pct (USD) | $214,000 |
| Max (USD) | $755,000 |
| Skewness | 1.88 |

![SalePrice Distribution](figures/eda_price_distribution.png)

## 3. Missing Values in Full Raw Dataset (81 Columns)
19 columns in the raw 81-column dataset contain missing values (mostly indicating 'No Pool', 'No Alley', 'No Fence', 'No Garage', or 'No Basement' rather than true random missingness):

| Column | Missing Count | Missing % |
| --- | ---: | ---: |
| `PoolQC` | 1453 | 99.52% |
| `MiscFeature` | 1406 | 96.30% |
| `Alley` | 1369 | 93.77% |
| `Fence` | 1179 | 80.75% |
| `MasVnrType` | 872 | 59.73% |
| `FireplaceQu` | 690 | 47.26% |
| `LotFrontage` | 259 | 17.74% |
| `GarageType` | 81 | 5.55% |
| `GarageYrBlt` | 81 | 5.55% |
| `GarageFinish` | 81 | 5.55% |
| `GarageQual` | 81 | 5.55% |
| `GarageCond` | 81 | 5.55% |
| `BsmtExposure` | 38 | 2.60% |
| `BsmtFinType2` | 38 | 2.60% |
| `BsmtQual` | 37 | 2.53% |
| `BsmtCond` | 37 | 2.53% |
| `BsmtFinType1` | 37 | 2.53% |
| `MasVnrArea` | 8 | 0.55% |
| `Electrical` | 1 | 0.07% |

For the 15 structured features used in our prediction pipeline, missingness is 0 in the historical dataset, and `SimpleImputer` (median for numeric, most frequent for categorical) is still included in the pipeline to handle partial/missing inputs safely in production.

## 4. Outliers & Data Quality
Following the dataset author's guidance, extreme living-area anomalies (`GrLivArea > 4,000 sq ft` and `SalePrice < $300,000`) represent unusual partial sales:

| Id | Neighborhood | BldgType | GrLivArea (sq ft) | OverallQual | SalePrice (USD) |
| ---: | --- | --- | ---: | ---: | ---: |
| 524 | Edwards | 1Fam | 4,676 | 10 | $184,750 |
| 1299 | Edwards | 1Fam | 5,642 | 10 | $160,000 |

To avoid test-set cherry-picking, these anomalies are removed **only from the training split** during model fitting.

![Living Area vs SalePrice](figures/eda_area_vs_price.png)

## 5. Location (`Neighborhood`) Coverage
All 25 Ames neighborhoods are covered, with sample sizes ranging from 2 (`Blueste`) to 225 (`NAmes`). Low-count neighborhoods (e.g., `Blueste` n=2, `NPkVill` n=9) exhibit higher variance, which motivates Bayesian smoothing for training-only neighborhood statistics.

| Neighborhood | Count | Median Price (USD) | Mean Price (USD) |
| --- | ---: | ---: | ---: |
| `NridgHt` | 77 | $315,000 | $316,271 |
| `NoRidge` | 41 | $301,500 | $335,295 |
| `StoneBr` | 25 | $278,000 | $310,499 |
| `Timber` | 38 | $228,475 | $242,247 |
| `Somerst` | 86 | $225,500 | $225,380 |
| `Veenker` | 11 | $218,000 | $238,773 |
| `Crawfor` | 51 | $200,624 | $210,625 |
| `ClearCr` | 28 | $200,250 | $212,565 |
| `CollgCr` | 150 | $197,200 | $197,966 |
| `Blmngtn` | 17 | $191,000 | $194,871 |
| `NWAmes` | 73 | $182,900 | $189,050 |
| `Gilbert` | 79 | $181,000 | $192,855 |
| `SawyerW` | 59 | $179,900 | $186,556 |
| `Mitchel` | 49 | $153,500 | $156,270 |
| `NPkVill` | 9 | $146,000 | $142,694 |
| `NAmes` | 225 | $140,000 | $145,847 |
| `SWISU` | 25 | $139,500 | $142,591 |
| `Blueste` | 2 | $137,500 | $137,500 |
| `Sawyer` | 74 | $135,000 | $136,793 |
| `BrkSide` | 58 | $124,300 | $124,834 |
| `Edwards` | 100 | $121,750 | $128,220 |
| `OldTown` | 113 | $119,000 | $128,225 |
| `BrDale` | 16 | $106,000 | $104,494 |
| `IDOTRR` | 37 | $103,000 | $100,124 |
| `MeadowV` | 17 | $88,000 | $98,576 |

![Neighborhood Coverage](figures/eda_neighborhood_coverage.png)

## 6. Property Type (`BldgType`) & Market Time (`YrSold`) Coverage
| BldgType | Count | Median Price (USD) | Mean Price (USD) |
| --- | ---: | ---: | ---: |
| `1Fam` | 1220 | $167,900 | $185,764 |
| `TwnhsE` | 114 | $172,200 | $181,959 |
| `Duplex` | 52 | $135,980 | $133,541 |
| `Twnhs` | 43 | $137,500 | $135,912 |
| `2fmCon` | 31 | $127,500 | $128,432 |

| YrSold | Count | Median Price (USD) | Mean Price (USD) |
| ---: | ---: | ---: | ---: |
| 2006 | 314 | $163,995 | $182,549 |
| 2007 | 329 | $167,000 | $186,063 |
| 2008 | 304 | $164,000 | $177,361 |
| 2009 | 338 | $162,000 | $179,432 |
| 2010 | 175 | $155,000 | $177,394 |

![Property Type and Sale Year](figures/eda_bldgtype_and_year.png)
