"""Rebuild the nominations, then replay both rounds from the device receipt."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from statistics import geometric_mean, median

if __package__:
    from . import pack, report
    from ..ac.run import pick
else:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from bc import pack, report
    from ac.run import pick

EVIDENCE = pack.STUDY / "agent-bc"


class Experiment(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads((EVIDENCE / "result.json").read_bytes())
        cls.runs = cls.data["results"]

    def test_nominations_and_evidence(self):
        kb = json.loads((EVIDENCE / "facts.json").read_bytes())
        self.assertEqual(hashlib.sha256((EVIDENCE / "facts.json").read_bytes()).hexdigest(),
                         "486ee3c4bb3248386ee53991c0782ba67a15f38641f6aa2a3eebf6fc096940a6")
        inputs = json.loads((pack.STUDY / "agent-ac/inputs.json").read_bytes())
        _, plan = pack.build(kb)
        for op, spec in plan.items():
            anchor = inputs[op]["shared"]
            for fact in kb["matches"][op]:
                self.assertEqual((fact["status"], fact["device"], fact["op"], fact["case"]),
                                 ("published", "Ascend910B2C", anchor["op"], anchor["case"]))
            self.assertEqual(spec["noms"]["C"], inputs[op]["noms"]["C"])
            self.assertEqual(len(set(spec["noms"]["B"])), 3)
            self.assertLessEqual(len(set(spec["noms"]["B"]) - set(spec["noms"]["C"])), 1)
        for r in self.runs:
            spec = plan[r["op"]]
            self.assertEqual(r["noms"], spec["noms"])
            self.assertEqual(set(r["rank"]), set(spec["choices"]))
            self.assertEqual(set(r["checks"]), set(r["rank"]) - {"base"})
            self.assertEqual(set(r["final"]), set(r["selected"].values()) - {"base"})
            self.assertFalse(r["errors"])
            self.assertEqual("edit_direct" in r, "slot" in spec)

    def test_top_p_and_live_fallback(self):
        old = json.loads((pack.STUDY / "agent-ac/result.json").read_bytes())["results"]
        changes = [(r["op"], r["shape"][0], a, pick(r, a)) for r in old for a in "AC"
                   if r["selected"][a] != pick(r, a)]
        self.assertEqual(changes, [("topp", 16, "C", "w768")])
        r, = [r for r in self.runs if "rescue" in r]
        self.assertEqual(r["shape"], [16, 128256])
        self.assertEqual(report.measure(r["rescue"])["wins"], 6)
        s, = [r for r in self.runs if r["op"] == "ssd" and r["shape"][1] == 2048]
        self.assertEqual(pick(s, "C", first_only=True), "base")
        self.assertEqual(pick(s, "C"), "inplace")
        self.assertEqual(report.measure(s["final"]["inplace"])["wins"], 6)

    def test_replay_and_direction(self):
        self.assertEqual(hashlib.sha256((EVIDENCE / "result.json").read_bytes()).hexdigest(),
                         "2595258c9dac9bfeb8ec2b5859bd1fbcbda520046d8f0433df5e4afe2904752b")
        self.assertEqual(self.data["seeds"], [75, 193, 389, 887])
        rows = [report.record(r) for r in self.runs]
        self.assertEqual([sum(r.get(a+"_wins") == 6 for r in rows if r["holdout"]) for a in "CB"], [10, 9])
        for key, reduction in [("direct", 0.0091918), ("confirm", 0.0079717)]:
            ratios = []
            for r, row in zip(self.runs, rows):
                same = r["selected"]["B"] == r["selected"]["C"]
                self.assertEqual(key in r, not same)
                if not same:
                    self.assertEqual(r["confirm_seed"], 991)
                ratio = 1 if same else median(r[key][0])/median(r[key][1])
                self.assertAlmostEqual(ratio, 1/row.get(key+"_speedup", 1))
                ratios.append(ratio)
            self.assertAlmostEqual(1-geometric_mean(ratios), reduction, places=6)
        with tempfile.TemporaryDirectory() as tmp:
            report.generate(self.data, Path(tmp))
            for name in ("cases.csv", "README.md"):
                self.assertEqual((Path(tmp) / name).read_text("utf8"), (EVIDENCE / name).read_text("utf8"))


if __name__ == "__main__":
    unittest.main()
