import unittest
import pandas as pd
from mlbench import benchmark

class TestGroupSplit(unittest.TestCase):
    def test_group_isolation(self):
        data = [{"sample": g*10+j, "signal": j%2 + g/100, "subject":g, "target":j%2}
                for g in range(24) for j in range(6)]
        result = benchmark(pd.DataFrame(data), "target", folds=3, group_column="subject")
        self.assertEqual(result["checks"]["holdout_group_overlap"], 0)
        self.assertNotIn("subject", result["numeric_features"])
        self.assertEqual(result["checks"]["group_column"], "subject")
