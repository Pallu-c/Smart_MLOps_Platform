"""Smoke tests for the ML contract. Run from backend with: python -m unittest discover -s tests."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import unittest
import numpy as np
import pandas as pd
from services.ml import train, infer_target


class MLContractTests(unittest.TestCase):
    def test_classification_excludes_target_proxies_and_keeps_test_separate(self):
        rng = np.random.default_rng(42)
        n = 160
        age = rng.integers(20, 60, n)
        overtime = rng.choice(["Yes", "No"], n)
        target = np.where((age < 30) & (overtime == "Yes"), "Yes", "No")
        frame = pd.DataFrame({
            "Age": age,
            "Over Time": overtime,
            "Attrition": target,
            "CF_attrition label": (target == "Yes").astype(int),
            "CF_current Employee": (target == "No").astype(int),
            "Employee Number": np.arange(n),
            "constant": 1
        })
        result = train(frame, "Attrition")
        excluded = {item["feature"] for item in result["excluded_features"]}
        self.assertIn("CF_attrition label", excluded)
        self.assertIn("CF_current Employee", excluded)
        self.assertIn("Employee Number", excluded)
        self.assertIn("constant", excluded)
        self.assertEqual(result["metrics"]["evaluation_split"], "untouched_test")
        self.assertGreater(result["validation_rows"], 0)
        self.assertGreater(result["testing_rows"], 0)
        self.assertTrue(all("selection_score" in item for item in result["model_comparison"]))

    def test_regression_returns_regression_metrics(self):
        rng = np.random.default_rng(7)
        x = rng.normal(size=120)
        frame = pd.DataFrame({"feature": x, "target": 3 * x + rng.normal(scale=0.1, size=120)})
        result = train(frame, "target")
        self.assertEqual(result["problem_type"], "regression")
        self.assertIn("r2", result["metrics"])
        self.assertIn("mae", result["metrics"])
        self.assertIn("rmse", result["metrics"])
        self.assertEqual(result["metrics"]["evaluation_split"], "untouched_test")

    def test_target_detection_never_guesses_last_column(self):
        frame = pd.DataFrame({"age": [20, 30, 40], "income": [100, 200, 300]})
        self.assertEqual(infer_target(frame), (None, 0.0))

    def test_target_detection_asks_for_choice_when_multiple_candidates_exist(self):
        from services.ml import detect_target
        frame = pd.DataFrame({
            "target": ["yes", "no", "yes"],
            "outcome": ["no", "yes", "no"],
            "age": [20, 30, 40]
        })
        result = detect_target(frame)
        self.assertIsNone(result["column"])
        self.assertTrue(result["ambiguous"])
        self.assertEqual(set(result["candidates"]), {"target", "outcome"})

    def test_numeric_binary_target_is_classification_and_override_works(self):
        rng = np.random.default_rng(11)
        x = rng.normal(size=160)
        frame = pd.DataFrame({"feature": x, "flag": (x > 0).astype(int)})
        auto = train(frame, "flag")
        self.assertEqual(auto["problem_type"], "classification")
        levels = pd.DataFrame({"feature": np.arange(160), "rating": np.tile([1,2,3,4,5], 32)})
        forced = train(levels, "rating", problem_type="classification")
        self.assertEqual(forced["problem_type"], "classification")
        self.assertTrue(forced["problem_detection"]["user_override"])

    def test_missing_feature_values_are_supported(self):
        rng = np.random.default_rng(13)
        n = 160
        frame = pd.DataFrame({"numeric": rng.normal(size=n), "category": rng.choice(["A", "B", None], n),
                              "target": np.tile(["yes", "no"], n//2)})
        frame.loc[::7, "numeric"] = np.nan
        result = train(frame, "target")
        self.assertEqual(result["problem_type"], "classification")
        self.assertTrue(result["trained"])


    def test_product_review_text_column_uses_text_features(self):
        from services.ml import _make_preprocessor
        rows = 120
        reviews = [
            ("excellent product works great and arrived quickly" if i % 2 else "poor quality broken item and very disappointing")
            + f" order reference {i}"
            for i in range(rows)
        ]
        frame = pd.DataFrame({
            "review_text": reviews,
            "verified_purchase": np.tile(["yes", "no"], rows // 2),
            "rating": np.tile([1, 5], rows // 2)
        })
        preprocessor = _make_preprocessor(frame.drop(columns=["rating"]))
        transformed = preprocessor.fit_transform(frame.drop(columns=["rating"]))
        self.assertEqual(transformed.shape[0], rows)
        self.assertGreater(transformed.shape[1], 2)
        # A text column should be vectorized rather than one-hot encoded as unique reviews.
        self.assertTrue(any(name.startswith("text_") for name, _, _ in preprocessor.transformers_))

    def test_very_high_missingness_feature_is_excluded_and_reported(self):
        rng = np.random.default_rng(19)
        n = 160
        sparse = np.array([float(i) if i < 8 else np.nan for i in range(n)], dtype=object)
        frame = pd.DataFrame({"signal": rng.normal(size=n), "mostly_missing": sparse,
                              "target": np.tile(["yes", "no"], n//2)})
        result = train(frame, "target")
        excluded = {item["feature"]: item["reason"] for item in result["excluded_features"]}
        self.assertIn("mostly_missing", excluded)
        report = {item["feature"]: item for item in result["missing_value_report"]}
        self.assertEqual(report["mostly_missing"]["action"], "excluded from model features")


if __name__ == "__main__":
    unittest.main()
