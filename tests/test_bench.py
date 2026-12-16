import unittest
import pandas as pd
from mlbench.core import benchmark, demo_dataset
from mlbench.report import render_html


class TestBench(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        frame, target = demo_dataset("iris")
        cls.result = benchmark(frame, target, seed=17, folds=3)

    def test_cv_order(self):
        scores = [r["macro_f1_mean"] for r in self.result["cv_leaderboard"]]
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertEqual(self.result["selected_model"], self.result["cv_leaderboard"][0]["model"])

    def test_split_and_report(self):
        self.assertEqual(self.result["train_rows"] + self.result["holdout_rows"],
                         self.result["rows_after_exact_deduplication"])
        self.assertIn("Held-out evaluation", render_html(self.result))

    def test_conflicting_duplicate(self):
        df = pd.DataFrame({"x": [1, 1, 2, 3], "label": [0, 1, 0, 1]})
        with self.assertRaisesRegex(ValueError, "conflicting"):
            benchmark(df, "label", folds=2)

    def test_missing_target(self):
        with self.assertRaises(ValueError):
            benchmark(pd.DataFrame({"x": [1, 2]}), "missing")
