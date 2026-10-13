import os
import sys
import unittest

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from app.inference.image_pipeline import analyze_ultrasound_image
from app.inference.model_loader import ModelManager


class TestApiInference(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mgr = ModelManager(base_dir=PROJECT_ROOT)
        cls.sample_path = os.path.join(PROJECT_ROOT, "tests", "sample_data", "sample_heart_chd.png")

    def test_heart_analysis(self):
        self.assertTrue(os.path.exists(self.sample_path), f"Sample image not found: {self.sample_path}")
        with open(self.sample_path, "rb") as f:
            file_bytes = f.read()

        result = analyze_ultrasound_image(file_bytes, force_anatomy="heart", model_mgr=self.mgr)
        self.assertEqual(result.get("status"), "success")
        self.assertIn("heart", result)
        heart_res = result["heart"]
        self.assertIn("image_only", heart_res)
        self.assertIn("roi_guided", heart_res)
        self.assertIn("predicted_class", heart_res["image_only"])
        self.assertIn("explainability", heart_res)


if __name__ == "__main__":
    unittest.main()
