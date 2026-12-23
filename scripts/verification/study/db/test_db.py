"""Offline checks for feedback, frozen controls and the independent admission gate."""
import json
from pathlib import Path
import unittest

if __package__:
    from . import feedback, pack, report
else:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from study.db import feedback, pack, report


class Feedback(unittest.TestCase):
    def test_controls_match_prior_builds(self):
        files, plan = pack.build()
        facts = json.loads((pack.bc.STUDY / "agent-bc/facts.json").read_bytes())
        for arm, (sources, original) in (("A", pack.ac.build()), ("B", pack.bc.build(facts))):
            self.assertEqual(set(plan), set(original))
            for op, before in original.items():
                spec = plan[op]
                for key in ("case", "variant", "hidden"):
                    self.assertEqual(spec[key], before[key])
                self.assertEqual(spec["noms"][arm], before["noms"][arm])
                for key in ["base", *before["noms"][arm]]:
                    self.assertEqual(files[spec["choices"][key]], sources[before["choices"][key]])

    def test_feedback_changes_or_restores_proposal(self):
        spec = dict(start="first", reserve="safe", options=["load", "vec"])
        self.assertEqual(feedback.propose("add", spec, [])[0], "first")
        first = dict(key="first", advance=True, profile=dict(
            baseline=dict(longest_us=10),
            candidate=dict(longest_us=8, counters=dict(aiv_vec_ratio=.2, aiv_mte2_ratio=.6))))
        self.assertEqual(feedback.propose("add", spec, [first]), ("load", "pipeline"))
        second = dict(key="load", advance=True, profile=dict(
            baseline=dict(longest_us=8),
            candidate=dict(longest_us=7, counters=dict(aiv_vec_ratio=.7, aiv_mte2_ratio=.2))))
        history = [first, second]
        self.assertEqual(feedback.propose("add", spec, history), ("vec", "changed-pipeline"))
        second["profile"]["candidate"]["counters"]["aiv_mte3_ratio"] = .8
        self.assertEqual(feedback.propose("add", spec, history), ("vec", "other-axis"))
        second["advance"] = False
        second["profile"]["candidate"]["longest_us"] = 9
        self.assertEqual(feedback.propose("add", spec, history), ("safe", "restore"))
        failed = [dict(key="first", error="compile")]
        self.assertEqual(feedback.propose("add", spec, failed), ("safe", "rejected"))
        failed.append(dict(key="safe", error="check"))
        self.assertEqual(feedback.propose("add", spec, failed), ("load", "rejected"))

    def test_hybrid_observations(self):
        for mac, longest, expected in ((.8, 60, 0), (.4, 40, 1)):
            profile = dict(tasks=20, longest_us=longest, sum_us=100, counters=dict(aic_mac_ratio=mac))
            self.assertEqual(feedback.direction("ssd", profile), expected)
            self.assertEqual(feedback.direction("topp", profile), expected)


class Receipt(unittest.TestCase):
    def test_replay_hardware_history(self):
        data = json.loads((pack.bc.STUDY / "agent-db/result.json").read_bytes())
        report.replay(data)
        rows = [report.record(r) for r in data["results"]]
        self.assertEqual([sum(r["holdout"] and r.get(a+"_wins") == 6 for r in rows)
                          for a in "ABDP"], [7, 9, 10, 9])
        self.assertEqual(sum(r["D_vs_B"] == "unresolved" for r in rows), 12)
        self.assertEqual(sum(r["direct_AD_wins"] == r["confirm_AD_wins"] == 6
                             for r in rows if r["direct_AD_outcome"] != "同选"), 9)
        data["feedback"]["minp"][2]["key"] = "split12wide"
        with self.assertRaises(ValueError):
            report.replay(data)

    def setUp(self):
        def pair(x, y):
            return [[x] * 6, [y] * 6]

        times = dict(a=10, b=8, d=6)
        checks = {key: pair(12, value) for key, value in times.items()}
        self.r = dict(op="add", case="mock", status="ok", errors={},
                      noms={arm: [arm.lower(), "slow1", "slow2"] for arm in "ABD"},
                      rank={k: [v] * 3 for k, v in dict(times, base=12, slow1=13, slow2=14).items()},
                      checks=checks, final=checks, selected=dict(A="a", B="b", D="d"),
                      protected="d", guard=pair(8, 6),
                      direct=dict(AB=pair(10, 8), AD=pair(10, 6), BD=pair(8, 6)),
                      confirm=dict(AB=pair(10, 8), AD=pair(10, 9), BD=pair(8, 9)))

    def test_guard_independent_of_direct_and_confirm(self):
        row = report.record(self.r)
        self.assertEqual(row["direct_BP_delta_us"], -2)
        self.assertEqual(row["confirm_BP_delta_us"], 1)
        self.r["guard"][1][-1] = 8
        self.r["protected"] = "b"
        row = report.record(self.r)
        self.assertEqual(row["guard_wins"], 5)
        self.assertEqual(row["direct_BP_outcome"], "同选")
        self.assertEqual(row["confirm_AP_speedup"], 10/8)

    def test_identical_choices_need_no_pairs(self):
        self.r.pop("guard")
        self.r.update(selected=dict.fromkeys("ABD", "b"), protected="b", direct={}, confirm={},
                      noms=dict.fromkeys("ABD", self.r["noms"]["B"]))
        row = report.record(self.r)
        self.assertEqual(row["direct_BD_speedup"], 1)
        self.assertEqual(row["confirm_AP_delta_us"], 0)

    def test_reject_inconsistent_receipts(self):
        for change in (dict(protected="b"), dict(selected=dict(A="base", B="b", D="d")),
                       dict(guard=[[8] * 6, [6] * 5]), dict(confirm=dict(self.r["confirm"], BD=[[8], [6]]))):
            with self.subTest(change=change), self.assertRaises(ValueError):
                report.record(dict(self.r, **change))


if __name__ == "__main__":
    unittest.main()
