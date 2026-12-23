import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from optimizer_feedback import plan, review


class FeedbackTest(unittest.TestCase):
    def setUp(self):
        self.data = dict(evidence="profile", change="branch", revision="first",
                         bottleneck="load", falsifier="load unchanged", base_us=100,
                         expected_us=[70, 80], resources={"UB": [1024, 2048]})
        self.saved = plan(self.data, b"kernel")

    def test_rebase_with_measured_parent(self):
        for time, outcome in [(34, "faster"), (35, "inside"), (40, "inside"), (41, "slower")]:
            result = review(self.saved, dict(sha256=self.saved["sha256"], base_us=50,
                                             status="ok", actual_us=time))
            self.assertEqual(result["outcome"], outcome)
            self.assertEqual(result["paired_range_us"], [35, 40])

    def test_invalid_branches_have_no_speed(self):
        result = review(self.saved, dict(sha256=self.saved["sha256"], status="failed", error="L0"))
        self.assertEqual(result["outcome"], "invalid")
        self.assertNotIn("gain_pct", result)
        with self.assertRaises(ValueError):
            review(self.saved, dict(sha256="edited"))

    def test_bad_forecasts(self):
        for key, value in [("evidence", ""), ("revision", " "), ("expected_us", [90, 85]),
                           ("base_us", float("nan")), ("resources", {}), ("resources", {"UB": [3, 2]})]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                plan(dict(self.data, **{key: value}), b"test")


if __name__ == "__main__":
    unittest.main()
