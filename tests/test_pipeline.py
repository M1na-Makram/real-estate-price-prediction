"""Unit and integration tests for preprocessing, anti-leakage, and saved pipeline."""

import unittest

import joblib
import numpy as np
import pandas as pd

from src.config import ALL_FEATURES, MODEL_PATH
from src.features import PropertyFeatureEngineer


SAMPLE_PROPERTY = {
    "Neighborhood": "CollgCr",
    "BldgType": "1Fam",
    "HouseStyle": "2Story",
    "GrLivArea": 1750,
    "LotArea": 9800,
    "TotalBsmtSF": 950,
    "BedroomAbvGr": 3,
    "FullBath": 2,
    "TotRmsAbvGrd": 7,
    "YearBuilt": 2002,
    "YearRemodAdd": 2003,
    "OverallQual": 7,
    "GarageCars": 2,
    "Fireplaces": 1,
    "CentralAir": "Y",
}


class TestPipeline(unittest.TestCase):
    def test_neighborhood_stats_are_training_only_and_handle_unseen(self):
        train_X = pd.DataFrame([
            {**SAMPLE_PROPERTY, "Neighborhood": "CollgCr", "GrLivArea": 1000},
            {**SAMPLE_PROPERTY, "Neighborhood": "OldTown", "GrLivArea": 1000},
        ])
        train_y = pd.Series([200000.0, 100000.0])

        eng = PropertyFeatureEngineer(smoothing=0.0).fit(train_X, train_y)
        test_X = pd.DataFrame([
            {**SAMPLE_PROPERTY, "Neighborhood": "CollgCr", "GrLivArea": 1500},
            {**SAMPLE_PROPERTY, "Neighborhood": "UnseenPlace", "GrLivArea": 1500},
        ])
        transformed = eng.transform(test_X)
        self.assertAlmostEqual(transformed.loc[0, "NeighborhoodTrainAvgPPSF"], 200.0, places=4)
        self.assertAlmostEqual(transformed.loc[1, "NeighborhoodTrainAvgPPSF"], 150.0, places=4)

    def test_saved_pipeline_runs_end_to_end_and_handles_missing(self):
        self.assertTrue(MODEL_PATH.exists(), "Run `python -m src.train` before tests.")
        pipeline = joblib.load(MODEL_PATH)

        clean_df = pd.DataFrame([SAMPLE_PROPERTY])[ALL_FEATURES]
        pred = float(pipeline.predict(clean_df)[0])
        self.assertGreater(pred, 50000.0)
        self.assertLess(pred, 1000000.0)

        # Verify pipeline's internal SimpleImputer handles missing values at inference
        partial_row = {**SAMPLE_PROPERTY, "TotalBsmtSF": np.nan, "GarageCars": np.nan, "CentralAir": None}
        partial_df = pd.DataFrame([partial_row])[ALL_FEATURES]
        partial_pred = float(pipeline.predict(partial_df)[0])
        self.assertTrue(np.isfinite(partial_pred))
        self.assertGreater(partial_pred, 50000.0)


if __name__ == "__main__":
    unittest.main()
