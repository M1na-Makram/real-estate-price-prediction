"""Leakage-free feature engineering and preprocessing pipeline."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import CATEGORICAL_FEATURES, NUMERIC_FEATURES


class PropertyFeatureEngineer(BaseEstimator, TransformerMixin):
    """Derive deterministic property features and training-only neighborhood price/sq ft.

    Important anti-leakage rule:
    - Never compute price per sq ft from a row's own SalePrice.
    - Neighborhood average price per sq ft is estimated ONLY from (X, y) during fit()
      with Bayesian smoothing toward the global training mean.
    """

    def __init__(self, smoothing: float = 10.0, reference_year: int = 2010):
        self.smoothing = smoothing
        self.reference_year = reference_year

    def fit(self, X: pd.DataFrame, y=None):
        df = pd.DataFrame(X).copy()
        self.global_mean_ppsf_ = 120.0
        self.neighborhood_ppsf_ = {}

        if y is not None:
            y_arr = np.asarray(y, dtype=float)
            area = np.maximum(pd.to_numeric(df["GrLivArea"], errors="coerce").fillna(1400).to_numpy(), 1.0)
            row_ppsf = y_arr / area
            global_mean = float(np.nanmean(row_ppsf))
            self.global_mean_ppsf_ = global_mean

            temp = pd.DataFrame({
                "Neighborhood": df["Neighborhood"].astype(str).to_numpy(),
                "ppsf": row_ppsf,
            })
            stats = temp.groupby("Neighborhood")["ppsf"].agg(["count", "mean"])
            smoothed = (
                (stats["count"] * stats["mean"] + self.smoothing * global_mean)
                / (stats["count"] + self.smoothing)
            )
            self.neighborhood_ppsf_ = smoothed.to_dict()

        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = pd.DataFrame(X).copy()
        for col in NUMERIC_FEATURES:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        gr_liv = df["GrLivArea"].fillna(1464.0)
        bsmt = df["TotalBsmtSF"].fillna(0.0)
        yr_built = df["YearBuilt"].fillna(1973.0)
        yr_remod = df["YearRemodAdd"].fillna(yr_built)

        df["TotalSF"] = gr_liv + bsmt
        df["PropertyAge"] = np.maximum(self.reference_year - yr_built, 0.0)
        df["YearsSinceRemod"] = np.maximum(self.reference_year - yr_remod, 0.0)
        df["HasBasement"] = (bsmt > 0).astype(float)
        df["NeighborhoodTrainAvgPPSF"] = (
            df["Neighborhood"].astype(str).map(self.neighborhood_ppsf_).fillna(self.global_mean_ppsf_)
        )
        return df


ENGINEERED_NUMERIC_FEATURES = NUMERIC_FEATURES + [
    "TotalSF",
    "PropertyAge",
    "YearsSinceRemod",
    "HasBasement",
    "NeighborhoodTrainAvgPPSF",
]


def build_preprocessor() -> Pipeline:
    """Create the full preprocessing pipeline shared by training and inference."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    col_transformer = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, ENGINEERED_NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )

    return Pipeline(
        steps=[
            ("engineer", PropertyFeatureEngineer()),
            ("columns", col_transformer),
        ]
    )
