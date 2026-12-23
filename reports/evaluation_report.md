# Model Training & Held-Out Evaluation Report

- **Selected Final Model**: **Gradient Boosting** (`v20261223-225038`)
- **Selection Criterion**: Lowest 5-fold CV MAE inside the training split (`n=1167`)
- **Held-Out Test Split**: `292` unseen properties (20%, stratified by price quantiles)
- **Prediction Interval (80% Conformal)**: Relative residual quantiles `[-13.6%, +15.3%]`, empirical test coverage = **80.5%**

## 1. Candidate Model Comparison
| Model | Best Params | CV MAE (USD) | CV RMSE (USD) | CV R² | Test MAE (USD) | Test RMSE (USD) | Test R² |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Gradient Boosting | `{"model__regressor__learning_rate": 0.05, "model__regressor__max_depth": 3, "model__regressor__n_estimators": 250}` | $17,176 | $26,171 | 0.895 | $17,147 | $38,124 | 0.675 |
| Ridge Regression | `{"model__regressor__alpha": 5.0}` | $17,289 | $25,527 | 0.899 | $21,450 | $105,183 | -1.471 |
| Linear Regression | `default` | $17,348 | $25,679 | 0.898 | $21,541 | $105,353 | -1.479 |
| Lasso Regression | `{"model__regressor__alpha": 0.0005}` | $17,404 | $25,612 | 0.898 | $21,331 | $103,100 | -1.374 |
| Random Forest | `{"model__regressor__max_depth": null, "model__regressor__min_samples_leaf": 1, "model__regressor__n_estimators": 200}` | $18,311 | $27,399 | 0.885 | $17,909 | $36,339 | 0.705 |
| Baseline (Median) | `default` | $56,850 | $84,329 | -0.061 | $51,021 | $68,081 | -0.035 |

![Model Comparison](figures/eval_model_comparison.png)

## 2. Final Model Held-Out Diagnostics
![Actual vs Predicted and Residuals](figures/eval_residuals.png)

## 3. Practical Interpretability (Permutation Importance)
| Feature | MAE Increase if Shuffled (USD) |
| --- | ---: |
| `GrLivArea` | $13,270 |
| `OverallQual` | $11,229 |
| `TotalBsmtSF` | $6,978 |
| `YearRemodAdd` | $2,473 |
| `Neighborhood` | $2,416 |
| `LotArea` | $1,417 |
| `YearBuilt` | $1,131 |
| `GarageCars` | $831 |
| `Fireplaces` | $382 |
| `CentralAir` | $278 |
| `HouseStyle` | $191 |
| `BldgType` | $72 |
| `TotRmsAbvGrd` | $59 |
| `FullBath` | $24 |
| `BedroomAbvGr` | $5 |

![Feature Importance](figures/eval_feature_importance.png)

## 4. Residual Analysis on Held-Out Test Data

### 4.1 By Price Range
| Price Range | Count | MAE (USD) | RMSE (USD) | Mean Bias (Actual - Pred) |
| --- | ---: | ---: | ---: | ---: |
| <$130k | 79 | $15,716 | $23,984 | $-9,507 |
| $130k-$200k | 127 | $15,329 | $50,055 | $-2,202 |
| $200k-$300k | 68 | $20,270 | $25,430 | $+4,787 |
| >$300k | 18 | $24,453 | $30,542 | $+1,736 |

### 4.2 By Property Type (`BldgType`)
| BldgType | Count | MAE (USD) | RMSE (USD) | Mean Bias (Actual - Pred) |
| --- | ---: | ---: | ---: | ---: |
| `1Fam` | 238 | $17,620 | $41,088 | $-3,176 |
| `TwnhsE` | 23 | $19,152 | $23,788 | $+5,726 |
| `Twnhs` | 12 | $5,608 | $6,503 | $-167 |
| `Duplex` | 11 | $15,938 | $21,821 | $+2,741 |
| `2fmCon` | 8 | $16,267 | $21,928 | $-9,720 |

### 4.3 By Sale Year (`YrSold`)
| YrSold | Count | MAE (USD) | RMSE (USD) |
| --- | ---: | ---: | ---: |
| 2006 | 70 | $15,107 | $19,967 |
| 2007 | 63 | $14,296 | $18,352 |
| 2008 | 65 | $25,206 | $70,761 |
| 2009 | 71 | $14,767 | $23,001 |
| 2010 | 23 | $15,732 | $23,084 |

### 4.4 By Location (`Neighborhood`, sorted by highest MAE)
| Neighborhood | Count | MAE (USD) | RMSE (USD) | Mean Bias (Actual - Pred) |
| --- | ---: | ---: | ---: | ---: |
| `Edwards` | 17 | $52,757 | $134,097 | $-34,262 |
| `Blmngtn` | 2 | $43,117 | $43,169 | $+43,117 |
| `IDOTRR` | 3 | $32,369 | $35,487 | $-1,751 |
| `NoRidge` | 8 | $31,510 | $35,665 | $-12,634 |
| `Veenker` | 3 | $30,707 | $34,608 | $+25,103 |
| `StoneBr` | 5 | $28,075 | $35,149 | $+14,819 |
| `NWAmes` | 20 | $20,913 | $33,050 | $+4,593 |
| `BrkSide` | 13 | $17,906 | $24,562 | $+4,852 |
| `Timber` | 13 | $17,566 | $19,340 | $-1,627 |
| `OldTown` | 31 | $17,382 | $22,531 | $-9,181 |
| `Crawfor` | 7 | $16,389 | $18,676 | $-6,935 |
| `Mitchel` | 9 | $16,250 | $23,076 | $+1,570 |
| `CollgCr` | 30 | $14,551 | $18,080 | $+1,643 |
| `Somerst` | 15 | $12,883 | $15,638 | $-1,365 |
| `NAmes` | 43 | $11,133 | $14,050 | $+954 |
| `SawyerW` | 10 | $11,034 | $17,726 | $-9,441 |
| `NridgHt` | 12 | $10,378 | $15,471 | $-7,743 |
| `Gilbert` | 18 | $9,459 | $12,565 | $+2,351 |
| `ClearCr` | 5 | $8,877 | $9,068 | $-1,058 |
| `MeadowV` | 4 | $8,323 | $11,389 | $+8,323 |
| `SWISU` | 4 | $8,241 | $10,135 | $+4,915 |
| `BrDale` | 4 | $7,917 | $8,469 | $+2,725 |
| `Sawyer` | 12 | $7,027 | $9,719 | $+304 |
| `Blueste` | 1 | $6,289 | $6,289 | $-6,289 |
| `NPkVill` | 3 | $5,426 | $6,291 | $-5,426 |