"""Offline archive replay. Synthetic records have no production IDs or credentials."""
import csv
import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from study import control, report
from study.test_control import ENV, result


def batch(pr, modules):
    target = dict(pr=pr, head=str(pr) * 40, modules=modules, hashes=control.hashes(modules))
    jobs = {j["id"]: j for j in control.plan(target, "private-user", "t1")}
    rows = [result(j) for j in jobs.values()]
    rows[-1]["candidate_samples"][0] = 11  # One loss vetoes an otherwise faster candidate.
    raw = dict(device=control.DEVICE, environment=ENV, results=rows)
    control.consume(jobs, raw, "t2")
    return raw, dict(jobs=list(jobs.values()), facts=control.publish(jobs))


class ReportTest(unittest.TestCase):
    def setUp(self):
        self.out = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.raw, self.snapshot = batch(8, ["add_cast"])

    def test_split_batches_and_samples(self):
        original, snapshot = batch(7, control.PROFILE)
        for key in snapshot:
            snapshot[key].extend(self.snapshot[key])
        for raw, count in ((original, 68), (self.raw, 3)):
            report.generate(raw, snapshot, self.out)
            with (self.out / "cases.csv").open(encoding="utf-8-sig") as fd:
                rows = list(csv.DictReader(fd))
            self.assertEqual(len(rows), count)
            self.assertEqual(json.loads(rows[0]["rank_us"]), raw["results"][0]["study"]["rank_us"])
            self.assertEqual(json.loads(rows[0]["baseline_samples"]), raw["results"][0]["baseline_samples"])
            self.assertEqual(rows[0]["decision"], "保留候选")
            self.assertEqual(rows[-1]["decision"], "保留基线")
            self.assertNotIn("private-user", str(rows))
        summary = (self.out / "summary.md").read_text(encoding="utf-8")
        self.assertIn("去重后共 1 条", summary)
        self.assertIn("采集成功 0/1 例", summary)
        self.assertNotIn("RMSNorm", summary)

    def test_reject_incomplete_or_changed_archive(self):
        for change in ("rank", "sample", "median", "source", "missing"):
            with self.subTest(change=change), self.assertRaises(ValueError):
                raw = deepcopy(self.raw)
                row = raw["results"][0]
                if change == "rank":
                    next(iter(row["study"]["rank_us"].values())).pop()
                elif change == "sample":
                    row["candidate_samples"].pop()
                elif change == "median":
                    row["baseline_samples"] = [20] * 6
                elif change == "source":
                    row["sha256"] = "0" * 64
                else:
                    raw["results"].pop()
                report.generate(raw, self.snapshot, self.out)

    def test_repeat_selection_and_postcheck_are_replayed(self):
        target = dict(pr=9, head="9"*40, modules=["add"], hashes=control.hashes(["add"]),
                      repeat={"add":["linear-bias-fp16", "linear-bias-fp32"]})
        jobs = {j["id"]:j for j in control.plan(target,"dev","t1")}
        rows = [result(j) for j in jobs.values()]
        for row in rows:
            row["study"]["audit"] = dict(seed=389, runner=target["hashes"]["experiment"], postcheck=True)
        raw = dict(device=control.DEVICE, environment=ENV, results=rows)
        control.consume(jobs, raw, "t2")
        snapshot = dict(jobs=list(jobs.values()), facts=control.publish(jobs))
        report.generate(raw, snapshot, self.out)
        with (self.out / "cases.csv").open(encoding="utf-8-sig") as fd:
            self.assertEqual([j["postcheck_seed"] for j in csv.DictReader(fd)], ["389","389"])
        with self.assertRaisesRegex(ValueError, "完整复验计划"):
            report.generate(dict(raw, results=rows[:1]), snapshot, self.out)
        rows[0]["study"]["audit"] = dict(seed=193, runner=target["hashes"]["experiment"], postcheck=True)
        with self.assertRaisesRegex(ValueError, "不一致"):
            report.generate(raw, snapshot, self.out)

    def test_reject_mixed_or_missing_pinned_runner(self):
        snapshot = deepcopy(self.snapshot)
        snapshot["jobs"][0]["experiment_sha"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "执行器版本"):
            report.generate(self.raw, snapshot, self.out)
        for job in snapshot["jobs"]:
            job["experiment_sha"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "reviewed experiment digest"):
            report.generate(self.raw, snapshot, self.out)
        for job in snapshot["jobs"]:
            del job["experiment_sha"]
        report.generate(self.raw, snapshot, self.out)

    def test_reject_missing_or_modified_publication(self):
        for change in ("missing", "duplicate", "evidence", "statement"):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "台账"):
                snapshot = deepcopy(self.snapshot)
                facts = snapshot["facts"]
                if change == "missing":
                    facts.pop(0)
                elif change == "duplicate":
                    facts.append(facts[0])
                elif change == "evidence":
                    next(f for f in facts if f["kind"] == "strategy")["evidence"].pop()
                else:
                    facts[0]["statement"] = "changed"
                report.generate(self.raw, snapshot, self.out)
