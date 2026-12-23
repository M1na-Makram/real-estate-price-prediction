"""API and validation tests covering valid, missing, invalid, and out-of-range inputs."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

import app.main as main_mod
import src.monitor as monitor_mod


VALID_PAYLOAD = {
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


class TestAPI(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.pred_log = Path(self.tmp_dir.name) / "predictions.jsonl"
        self.fb_log = Path(self.tmp_dir.name) / "feedback.jsonl"
        self.p1 = patch.object(main_mod, "PREDICTIONS_LOG_PATH", self.pred_log)
        self.p2 = patch.object(main_mod, "FEEDBACK_LOG_PATH", self.fb_log)
        self.p3 = patch.object(monitor_mod, "PREDICTIONS_LOG_PATH", self.pred_log)
        self.p4 = patch.object(monitor_mod, "FEEDBACK_LOG_PATH", self.fb_log)
        self.p1.start()
        self.p2.start()
        self.p3.start()
        self.p4.start()
        self.client = TestClient(main_mod.app)

    def tearDown(self):
        self.p1.stop()
        self.p2.stop()
        self.p3.stop()
        self.p4.stop()
        self.tmp_dir.cleanup()

    def test_web_ui_health_and_metadata(self):
        r_home = self.client.get("/")
        self.assertEqual(r_home.status_code, 200)
        self.assertIn("USD", r_home.text)
        self.assertIn("sq ft", r_home.text)

        r_health = self.client.get("/health")
        self.assertEqual(r_health.status_code, 200)
        self.assertEqual(r_health.json()["status"], "ok")

        r_meta = self.client.get("/metadata")
        self.assertEqual(r_meta.status_code, 200)
        self.assertIn("Neighborhood", r_meta.json()["options"])

    def test_predict_valid_and_feedback_monitoring(self):
        r = self.client.post("/predict", json=VALID_PAYLOAD)
        self.assertEqual(r.status_code, 200)
        data = r.json()
        self.assertEqual(data["currency"], "USD")
        self.assertEqual(data["area_unit"], "sq ft")
        self.assertGreater(data["estimated_price"], 50000)
        self.assertLess(data["prediction_interval"]["low"], data["estimated_price"])
        self.assertGreater(data["prediction_interval"]["high"], data["estimated_price"])

        r_fb = self.client.post(
            "/feedback",
            json={
                "actual_price_usd": 215000,
                "predicted_price_usd": data["estimated_price"],
                "Neighborhood": "CollgCr",
                "BldgType": "1Fam",
            },
        )
        self.assertEqual(r_fb.status_code, 200)

        r_mon = self.client.get("/monitor")
        self.assertEqual(r_mon.status_code, 200)
        mon = r_mon.json()
        self.assertEqual(mon["total_predictions_logged"], 1)
        self.assertEqual(mon["total_actual_sales_logged"], 1)
        self.assertIsNotNone(mon["rolling_accuracy"]["mae_usd"])

    def test_missing_required_field_rejected(self):
        bad = dict(VALID_PAYLOAD)
        del bad["GrLivArea"]
        r = self.client.post("/predict", json=bad)
        self.assertEqual(r.status_code, 422)

    def test_invalid_category_and_type_rejected(self):
        bad_cat = {**VALID_PAYLOAD, "Neighborhood": "InvalidDistrict"}
        self.assertEqual(self.client.post("/predict", json=bad_cat).status_code, 422)

        bad_type = {**VALID_PAYLOAD, "GrLivArea": "not_a_number"}
        self.assertEqual(self.client.post("/predict", json=bad_type).status_code, 422)

    def test_out_of_range_and_inconsistent_inputs_rejected(self):
        too_small = {**VALID_PAYLOAD, "GrLivArea": 50}
        self.assertEqual(self.client.post("/predict", json=too_small).status_code, 422)

        bad_qual = {**VALID_PAYLOAD, "OverallQual": 15}
        self.assertEqual(self.client.post("/predict", json=bad_qual).status_code, 422)

        remod_before_built = {**VALID_PAYLOAD, "YearBuilt": 2005, "YearRemodAdd": 1998}
        self.assertEqual(self.client.post("/predict", json=remod_before_built).status_code, 422)

        more_beds_than_rooms = {**VALID_PAYLOAD, "BedroomAbvGr": 6, "TotRmsAbvGrd": 4}
        self.assertEqual(self.client.post("/predict", json=more_beds_than_rooms).status_code, 422)


if __name__ == "__main__":
    unittest.main()
