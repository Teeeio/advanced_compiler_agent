"""Synthetic repeat comparisons. No private archive or hardware required."""
import csv
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from study import add_cast, control, minp_tile, repeat_report
from study.test_control import ENV, result


def batch(pr, repeat=False):
    modules = ["add_cast", "minp_tile"]
    target = dict(pr=pr, head=str(pr) * 40, modules=modules, hashes=control.hashes(modules))
    if repeat:
        target["repeat"] = dict(add_cast=list(add_cast.CASES), minp_tile=list(minp_tile.CASES)[:2])
    jobs = control.plan(target, "private-user", "")
    rows = []
    for i, job in enumerate(jobs):
        row = result(job)
        if repeat:
            row["study"]["audit"] = dict(seed=389, runner=job["experiment_sha"], postcheck=True)
            if i == 3:
                row["cpu_check"] = "failed"
        else:
            del job["experiment_sha"]
        if i == 1 or (repeat and i == 2):
            row["candidate_samples"][0] = 11  # One regression, even with the faster median.
        rows.append(row)
    control.consume({j["id"]: j for j in jobs}, dict(environment=ENV, device=control.DEVICE, results=rows), str(pr))
    return jobs


class RepeatTest(unittest.TestCase):
    def setUp(self):
        self.out = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.old, self.new = batch(7), batch(8, repeat=True)

    def test_comparison_and_public_fields(self):
        self.old[4]["sha256"] = "0" * 64  # Different implementation.
        repeat_report.generate(dict(jobs=self.new + self.old), 8, self.out)
        with (self.out / "comparison.csv").open(encoding="utf-8-sig") as f:
            rows = {r["case"]: r for r in csv.DictReader(f)}
        self.assertCountEqual((r["outcome"] for r in rows.values()), repeat_report.OUTCOMES)
        changed = rows[self.new[2]["case"]]
        self.assertEqual((changed["previous_wins"], changed["repeat_wins"]), ("6", "5"))
        self.assertEqual((changed["repeat_baseline_us"], changed["repeat_candidate_us"]), ("12.5", "8.0"))
        self.assertEqual(changed["postcheck_seed"], "389")
        self.assertEqual(rows[self.new[3]["case"]]["repeat_baseline_us"], "")
        self.assertEqual(rows[self.new[4]["case"]]["previous_selected"], "")
        summary = (self.out / "comparison.md").read_text(encoding="utf-8")
        self.assertIn("| 合计 | 全部 | 5 | 1 | 1 | 1 | 1 | 1 |", summary)
        self.assertIn("| 纯 TileLang | AddFwdOp | 3 |", summary)
        self.assertIn("| TileLang 混合 | MinPMaskFwdOp | 2 |", summary)
        self.assertNotIn("private-user", str(rows) + summary)

    def test_most_recent_matching_verified_only(self):
        other = batch(6) + batch(9)
        for key, value in (("environment", "Ascend950PR " + ENV), ("status", "failed"),
                           ("module", "add"), ("protocol", "other"), ("calls", 1)):
            with self.subTest(key=key):
                old = deepcopy(self.old)
                old[0][key] = value
                repeat_report.generate(dict(jobs=other + old + self.new), 8, self.out)
                with (self.out / "comparison.csv").open(encoding="utf-8-sig") as f:
                    rows = {r["case"]: r for r in csv.DictReader(f)}
                self.assertEqual(rows[self.new[0]["case"]]["previous_pr"], "6")
                self.assertEqual(rows[self.new[1]["case"]]["previous_pr"], "7")

    def test_invalid_identity_decision_timing_or_postcheck(self):
        for change in ("identity", "selected", "median", "pair", "seed", "runner", "postcheck", "repeat"):
            with self.subTest(change=change), self.assertRaises(ValueError):
                old, new = deepcopy(self.old), deepcopy(self.new)
                if change == "identity":
                    old[0]["id"] = "other"
                elif change == "selected":
                    old[0]["study"]["selected"] = "wrong"
                elif change == "median":
                    new[0]["baseline_us"] = 8
                elif change == "pair":
                    new[0]["baseline_samples"].pop()
                elif change == "repeat":
                    del new[0]["repeat"]
                else:
                    new[0]["study"]["audit"][change] = False
                repeat_report.generate(dict(jobs=old + new), 8, self.out)
        self.assertFalse((self.out / "comparison.csv").exists())
