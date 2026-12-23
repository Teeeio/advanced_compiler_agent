"""Replay the frozen receipt without accessing an NPU."""
import hashlib
import json
from pathlib import Path
from statistics import geometric_mean, median
import tempfile
import unittest

if __package__:
    from . import pack, report
else:
    import pack
    import report

ROOT = Path(__file__).resolve().parents[4]
EVIDENCE = ROOT / "reports/verification/910b2c-study/agent-ac"


class Replay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads((EVIDENCE / "result.json").read_bytes())
        cls.rows = cls.data["results"]

    def test_device_receipt_and_plan(self):
        self.assertEqual(hashlib.sha256((EVIDENCE / "result.json").read_bytes()).hexdigest(),
                         "978775f5a4f1d660f7d0c0605f8f5d05207b47ff442c57f11ef57dbde917b7ea")
        sources, plan = pack.build()
        inputs = json.loads((EVIDENCE / "inputs.json").read_bytes())
        self.assertEqual(self.data["seeds"], [75, 193, 389, 647])
        for r in self.rows:
            op = r["op"]
            spec, info = plan[op], inputs[op]
            self.assertEqual(info["source_sha256"], hashlib.sha256(sources[spec["module"]].encode()).hexdigest())
            self.assertEqual(r["noms"], spec["noms"])
            self.assertEqual(info["noms"], r["noms"])
            self.assertEqual(r["variant"], info["shared"]["start"])
            self.assertEqual(r["dtype"], info["shared"]["dtype"])
            shape = list(map(int, info["shared"]["shape"].split("×")))
            if r["holdout"]:
                size = int(r["case"].split("-holdout-")[1])
                self.assertIn(size, spec["hidden"])
                shape[1 if op == "ssd" else 0] = size
            self.assertEqual(r["shape"], shape)
            self.assertEqual(set(r["rank"]), set(spec["choices"]))
            self.assertEqual(set(r["checks"]), set(r["rank"]) - {"base"})
            self.assertEqual(set(r["final"]), set(r["selected"].values()) - {"base"})
            self.assertFalse(r["errors"])

    def test_summary_and_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            report.generate(self.data, Path(tmp))
            for name in ("README.md", "cases.csv"):
                self.assertEqual((Path(tmp) / name).read_text("utf8"), (EVIDENCE / name).read_text("utf8"))
        rows = [report.record(r) for r in self.rows]
        self.assertEqual([sum(r.get(a + "_wins") == 6 for r in rows if r["holdout"]) for a in "AC"], [7, 9])
        self.assertAlmostEqual(geometric_mean(r.get("direct_speedup", 1) for r in rows), 1.007271946)
        self.assertEqual(sum(r.get("ref_losses") == 6 for r in rows), 3)

    def test_topp_rejection_is_not_rewritten(self):
        r, = [r for r in self.rows if r["op"] == "topp" and r["shape"][0] == 16]
        self.assertLess(median(r["rank"]["editC"]), median(r["rank"]["w768"]))
        self.assertEqual(report.measure(r["checks"]["editC"])["wins"], 5)
        self.assertEqual(report.measure(r["checks"]["w768"])["wins"], 6)
        self.assertEqual(report.pick(r, "C"), "base")
        self.assertEqual(report.select(r, "C"), "w768")
        self.assertEqual(report.select(r, "C", first_only=True), "base")
        invalid = dict(r, errors={"w768": "postcheck:ValueError"})
        self.assertEqual(report.select(invalid, "C"), "w384")
        partial = dict(invalid, checks=dict(r["checks"], w384=[[2]*5, [1]*5]))
        self.assertEqual(report.select(partial, "C"), "base")
        self.assertEqual(report.select(dict(r, final={}, direct=None), "C"), "w768")
        self.assertEqual(report.record(r)["outcome"], "A 胜")
        with self.assertRaises(ValueError):
            report.record(dict(r, selected={"A": "w768", "C": "w768"}))

    def test_incomplete_pairs(self):
        with self.assertRaises(ValueError):
            report.measure([[1] * 6, [0.9] * 5])


if __name__ == "__main__":
    unittest.main()
