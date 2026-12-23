"""Data loading and leakage-aware train/test splitting."""

import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split

from src.config import (
    ALL_FEATURES,
    DATA_DIR,
    RANDOM_STATE,
    RAW_DATA_PATH,
    TARGET_COL,
    TEST_SIZE,
)


def load_raw_dataset(force_download: bool = False) -> pd.DataFrame:
    """Load Ames Housing from local cache or fetch from OpenML and cache it."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if RAW_DATA_PATH.exists() and not force_download:
        return pd.read_csv(RAW_DATA_PATH)

    dataset = fetch_openml(name="house_prices", as_frame=True, parser="auto")
    df = dataset.frame.copy()
    df.to_csv(RAW_DATA_PATH, index=False)
    return df


def make_leakage_aware_split(df: pd.DataFrame):
    """Split into train (80%) and held-out test (20%) stratified by price quantiles.

    Note:
    - Any target-dependent statistics (e.g. neighborhood price/sq ft) and
      preprocessing scalers/encoders MUST only be fitted on X_train, y_train.
    - Known Ames partial-sale outliers (GrLivArea > 4000 and SalePrice < 300000)
      are removed ONLY from the training set so the held-out test set remains
      a realistic uncurated evaluation sample.
    """
    work_df = df[ALL_FEATURES + [TARGET_COL, "YrSold"]].copy()
    price_bins = pd.qcut(work_df[TARGET_COL], q=5, labels=False, duplicates="drop")

    train_df, test_df = train_test_split(
        work_df,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=price_bins,
    )

    # Remove documented partial-sale anomalies only from training data
    outlier_mask = (train_df["GrLivArea"] > 4000) & (train_df[TARGET_COL] < 300000)
    train_df = train_df.loc[~outlier_mask].copy()

    X_train = train_df[ALL_FEATURES].reset_index(drop=True)
    y_train = train_df[TARGET_COL].reset_index(drop=True)
    X_test = test_df[ALL_FEATURES].reset_index(drop=True)
    y_test = test_df[TARGET_COL].reset_index(drop=True)

    return X_train, X_test, y_train, y_test, train_df, test_df


if __name__ == "__main__":
    raw = load_raw_dataset()
    X_tr, X_te, y_tr, y_te, _, _ = make_leakage_aware_split(raw)
    print(f"Loaded raw dataset: {raw.shape} -> saved to {RAW_DATA_PATH}")
    print(f"Train shape: {X_tr.shape}, Held-out Test shape: {X_te.shape}")
