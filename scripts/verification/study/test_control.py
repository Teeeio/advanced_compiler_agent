"""Offline study control tests. All times, PRs and profiling data are synthetic."""
import hashlib
import json
import tempfile
import unittest
from collections import Counter
from copy import deepcopy
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

from study import control


ENV = ("x86_64 Python=3.11.15 torch=2.10.0+cpu torch_npu=2.10.0 tilelang=0.1.4 "
       "devices=1 CANN=9.0.0 rank=75 check=193 NPU-Event-us warmup=3 ABBAx3")


def result(job):
    mod = import_module("study." + job["module"])
    names = list(mod.variants(job["case"]))
    ranks = {v: [9, 7, 8] if i == 1 else [10, 12, 11] for i, v in enumerate(names)}
    return dict(id=job["id"], head=job["head"], sha256=job["sha256"], cpu_check="passed",
                baseline_samples=[10, 11, 12, 13, 14, 15], candidate_samples=[8] * 6, error="",
                study=dict(calls=job["calls"], candidate=names[1], rank_us=ranks, rejected={}))


def consume(jobs, rows, env=ENV):
    report = dict(device="Ascend910B2C", environment=env, results=rows)
    control.consume(jobs, report, "t2")


class ControlTest(unittest.TestCase):
    def setUp(self):
        self.target = dict(pr=17, head="a" * 40, hashes=control.hashes())
        self.jobs = {j["id"]: j for j in control.plan(self.target, "dev", "t1")}
        self.add = next(j for j in self.jobs.values() if j["module"] == "add" and j["profile"])

    def test_plan_matches_ledger(self):
        data = Path(__file__).resolve().parents[1] / "ledger/data"
        groups = json.loads((data / "base.json").read_text(encoding="utf-8"))["byOp"]
        for file in ("extra-team.json", "extra-cases.json"):
            groups.update(json.loads((data / file).read_text(encoding="utf-8")))
        ops = {"AddFwdOp", "AmaxFwdOp", "RMSNormFwdOp", "MinPMaskFwdOp", "TopPMaskFwdOp"}
        expected = [(op, c["name"]) for op in ops for c in groups[op]["cases"]]
        rows = list(self.jobs.values())
        self.assertEqual(len(rows), 68)
        self.assertCountEqual([(j["op"], j["case"]) for j in rows], expected)
        self.assertEqual([j["calls"] for j in rows], [10] * 43 + [1] * 25)
        self.assertCountEqual([j["op"] for j in rows if j["profile"]], ops)
        for j in rows:
            self.assertEqual(j["sha256"], self.target["hashes"][j["module"]])
            self.assertEqual((j["status"], j["kb_status"]), ("queued", "pending_validation"))
        self.assertEqual(control.publish(self.jobs), [])

    def test_recheck_pins_the_unchanged_reference_and_only_failed_shapes(self):
        modules = ["add_cast", "topp_fix"]
        target = dict(self.target, modules=modules, hashes=control.hashes(modules))
        cases = control.plan(target, "dev", "t1")
        expected = [(j["op"], j["case"], j["calls"]) for j in self.jobs.values()
                    if j["module"] == "topp" or (j["module"] == "add" and
                    "cnn-" not in j["case"] and j["case"].endswith("-bf16"))]
        self.assertCountEqual([(j["op"], j["case"], j["calls"]) for j in cases], expected)
        self.assertEqual(len(cases), 12)
        self.assertEqual(set(target["hashes"]), {"add_cast", "topp", "topp_fix", "experiment"})
        script = control.prepare(cases, "https://example.invalid", "synthetic")
        self.assertIn("def reference(logits, p)", script)
        compile(script, "worker.py", "exec")
        target["hashes"]["topp"] = "0" * 64
        with self.assertRaises(ValueError):
            control.plan(target, "dev", "t1")

    def test_exact_archived_runner_and_tamper_rejection(self):
        old = b"# archived experiment\n"
        digest = hashlib.sha256(old).hexdigest()
        root = Path(self.enterContext(tempfile.TemporaryDirectory())) / "study"
        (root / "versions").mkdir(parents=True)
        archived = root / "versions" / (digest + ".py")
        archived.write_bytes(old)
        for name in ("experiment", "add", "../runner", "../client"):
            path = name + ".py"
            (root / path).write_bytes((control.HERE / path).read_bytes())
        with patch.object(control, "HERE", root):
            target = dict(self.target, modules=["add"], hashes=control.hashes(["add"]))
            current = control.plan(target, "dev", "t0")
            target["hashes"]["experiment"] = digest
            batch = control.plan(target, "dev", "t0")
            self.assertIn("# archived experiment", control.prepare(batch, "https://example.invalid", "fake"))
            with self.assertRaises(ValueError):
                control.prepare(current + batch, "https://example.invalid", "fake")
            archived.write_bytes(b"modified")
            with self.assertRaises(ValueError):
                control.prepare(batch, "https://example.invalid", "fake")
            with self.assertRaises(ValueError):
                control.plan(target, "dev", "t0")

    def test_reviewed_digests_and_queue_lifecycle(self):
        for name in ("add", "experiment"):
            changed = dict(self.target, hashes=dict(self.target["hashes"], **{name: "0" * 64}))
            with self.assertRaises(ValueError):
                control.plan(changed, "dev", "t1")
        pr = dict(state="open", draft=False, merged=False, user=dict(id=7, login="dev"),
                  base=dict(ref="team"), head=dict(sha=self.target["head"],
                                                   repo=dict(full_name="Teeeio/advanced_compiler_agent")))
        state = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (state / "study-target.json").write_text(json.dumps(self.target), encoding="utf-8")
        jobs = {}

        def refresh():
            control.refresh(state, jobs, [7], "now", {"/17": pr}.__getitem__)

        refresh()
        first, second = list(jobs.values())[:2]
        first["status"] = "running"
        consume(jobs, [result(second)])
        refresh()
        self.assertEqual(len(jobs), 68)
        self.assertEqual(jobs[first["id"]]["status"], "running")
        self.assertEqual(jobs[second["id"]]["status"], "verified")
        pr.update(state="closed", merged=True)
        refresh()
        self.assertEqual(len(control.publish(jobs)), 1)
        pr["head"]["sha"] = "b" * 40
        refresh()
        self.assertTrue(all(j["status"] == "superseded" and not j["fact_id"] for j in jobs.values()))
        self.assertEqual(control.publish(jobs), [])
        pr["head"]["sha"] = self.target["head"]
        pr["user"]["id"] = 8
        refresh()
        self.assertTrue(all(j["status"] == "superseded" for j in jobs.values()))

    def test_adoption_fallback_and_replay(self):
        win, slow, tie = [j for j in self.jobs.values() if j["module"] == "amax"][:3]
        rows = [result(j) for j in (win, slow, tie)]
        rows[1]["candidate_samples"][0] = 11  # better median, one regression
        rows[2]["study"]["rank_us"]["torch_amax"] = [8, 8, 8]
        consume(self.jobs, rows)
        self.assertEqual((win["baseline_us"], win["candidate_us"]), (12.5, 8))
        self.assertEqual(win["study"]["selected"], win["study"]["candidate"])
        for job in (slow, tie):
            self.assertEqual(job["study"]["selected"], job["study"]["baseline"])
        facts = control.publish(self.jobs)
        self.assertEqual([f["kind"] for f in facts], ["measurement"] * 3)
        consume(self.jobs, [dict(rows[0], cpu_check="failed")])
        self.assertEqual(control.publish(self.jobs), facts)

    def test_repeat_postcheck_required_and_disagreement_vetoes_strategy(self):
        cohort = [j for j in self.jobs.values() if j["module"] == "add" and
                  j["case"] in ("hidden-state-prefill-fp32", "llama-7b-ffn-fp32")]
        consume(self.jobs, [result(j) for j in cohort])
        original = control.publish(self.jobs)
        self.assertEqual(Counter(f["kind"] for f in original), {"measurement": 2, "strategy": 2})
        cfg = dict(pr=21, head="b"*40, modules=["add"], hashes=control.hashes(["add"]))
        case = cohort[0]["case"]
        for bad in ({}, {"add":[]}, {"add":[case,case]}, {"add":["missing"]}, {"amax":[case]}):
            with self.assertRaises(ValueError):
                control.plan(dict(cfg, repeat=bad), "dev", "t2")
        job, = control.plan(dict(cfg, repeat={"add":[case]}), "dev", "t2")
        self.assertTrue(job["repeat"])
        audit = dict(seed=389, runner=job["experiment_sha"], postcheck=True)
        for mode in ("missing", "seed", "runner", "postcheck", "failed", "slower", "agree"):
            with self.subTest(mode=mode):
                new = deepcopy(job)
                jobs = dict(self.jobs, **{new["id"]: new})
                row = result(new)
                if mode != "missing":
                    row["study"]["audit"] = audit.copy()
                if mode in audit:
                    row["study"]["audit"][mode] = {"seed":193, "runner":"0"*64, "postcheck":False}[mode]
                if mode == "slower":
                    row["candidate_samples"][0] = 16
                if mode == "failed":
                    row.update(cpu_check="failed", error="AssertionError")
                    row["study"]["stage"] = "postcheck"
                consume(jobs, [row])
                facts = control.publish(jobs)
                self.assertEqual(new["status"], "verified" if mode in ("agree","slower") else "failed")
                self.assertEqual(sum(f["kind"]=="strategy" for f in facts), 2 if mode=="agree" else 0)
                self.assertEqual(sum(f["kind"]=="measurement" for f in facts), 3 if mode in ("agree","slower") else 2)
                if mode == "failed":
                    self.assertIn("第三种子", new["reason"])
                new["status"] = "superseded"
                self.assertEqual(control.publish(jobs), original)

    def test_cross_shape_strategy_requires_every_case_in_cohort(self):
        cohort = [j for j in self.jobs.values()
                  if j["module"] == "rms" and "-prefill-bfloat16" in j["case"]]
        self.assertEqual(len(cohort), 4)
        consume(self.jobs, [result(j) for j in cohort[:-1]])
        self.assertEqual([f["kind"] for f in control.publish(self.jobs)], ["measurement"] * 3)
        last = cohort[-1]
        for outcome in ("failed", "slower", "passed"):
            with self.subTest(outcome=outcome):
                jobs = deepcopy(self.jobs)
                row = result(last)
                if outcome == "failed":
                    row["cpu_check"] = "failed"
                if outcome == "slower":
                    row["candidate_samples"] = [20] * 6
                consume(jobs, [row])
                facts = control.publish(jobs)
                counts = Counter(f["kind"] for f in facts)
                self.assertEqual(counts["strategy"], 4 if outcome == "passed" else 0)
                self.assertEqual(counts["measurement"], 3 if outcome == "failed" else 4)
                for f in facts:
                    if f["kind"] == "strategy":
                        self.assertEqual(f["evidence"], sorted(j["id"] for j in cohort))

    def test_add_strategy_requires_same_winner_and_excludes_broadcast(self):
        cohort = [j for j in self.jobs.values()
                  if j["module"] == "add" and j["case"].endswith("-fp32")]
        self.assertEqual(len(cohort), 4)
        for same in (True, False):
            jobs = deepcopy(self.jobs)
            rows = [result(j) for j in cohort]
            if not same:
                study = next(r["study"] for r in rows if "llama-7b-ffn" in r["id"])
                best = list(study["rank_us"])[2]
                study["rank_us"][best] = [6] * 3
                study["candidate"] = best
            consume(jobs, rows)
            strategies = [f["case"] for f in control.publish(jobs) if f["kind"] == "strategy"]
            self.assertCountEqual(strategies, ["hidden-state-prefill-fp32", "llama-7b-ffn-fp32"] if same else [])

    def test_environment_and_invalid_samples(self):
        job = next(j for j in self.jobs.values() if j["calls"] == 1)
        for value in ("CANN=9.0.0", "torch=2.10.0+cpu", "torch_npu=2.10.0", "tilelang=0.1.4",
                      "devices=1", "rank=75", "check=193", "ABBAx3", "NPU-Event-us", "warmup=3", "duplicate"):
            with self.subTest(value=value):
                env = ENV + " check=75" if value == "duplicate" else ENV.replace(value, value + "0")
                fresh = deepcopy(job)
                consume({fresh["id"]: fresh}, [result(fresh)], env)
                self.assertEqual(fresh["status"], "failed")
        for value in (0, -1, True, "3", float("nan"), float("inf"), 1e9):
            with self.subTest(value=value):
                fresh = deepcopy(job)
                row = result(fresh)
                row["candidate_samples"][1] = value
                consume({fresh["id"]: fresh}, [row])
                self.assertEqual(fresh["kb_status"], "rejected")
        row = result(job)
        row["study"]["calls"] = True
        consume(self.jobs, [row])
        self.assertEqual(job["status"], "failed")

    def test_ranking_cannot_hide_or_mislabel_a_candidate(self):
        row = result(self.add)
        base, best, other = row["study"]["rank_us"]
        for bad in ("base", "slower", "omit", "overlap", "unknown", "short", "negative"):
            with self.subTest(bad=bad):
                job = deepcopy(self.add)
                row = result(job)
                study = row["study"]
                ranks = study["rank_us"]
                if bad == "base":
                    study["candidate"] = base
                elif bad == "slower":
                    study["candidate"] = other
                elif bad == "omit":
                    del ranks[other]
                elif bad == "overlap":
                    study["rejected"][other] = "RuntimeError"
                elif bad == "unknown":
                    ranks["fake"] = [1] * 3
                elif bad == "short":
                    ranks[best].pop()
                else:
                    ranks[best][0] = -1
                consume({job["id"]: job}, [row])
                self.assertEqual(job["status"], "failed")
        row = result(self.add)
        del row["study"]["rank_us"][other]
        row["study"]["rejected"][other] = "RuntimeError"
        consume(self.jobs, [row])
        self.assertEqual(self.add["study"]["selected"], best)

    def test_only_scheduled_aggregate_profiles_are_retained(self):
        summary = dict(tasks=2, sum_us=11, longest_us=7, op_type="Add", counters={"vec_ratio": 0.3})
        profile = dict(baseline=summary, candidate=summary)
        unscheduled = next(j for j in self.jobs.values() if not j["profile"])
        for job, data in ((self.add, profile), (unscheduled, profile),
                          (self.add, dict(profile, raw="trace")),
                          (self.add, dict(profile, candidate=dict(summary, tasks=0))),
                          (self.add, dict(profile, candidate=dict(summary, counters={"vec_ratio": None})))):
            fresh = deepcopy(job)
            row = result(fresh)
            row["study"]["profile"] = data
            consume({fresh["id"]: fresh}, [row])
            self.assertEqual(fresh["status"], "verified")
            self.assertEqual(fresh["study"].get("profile"), profile if job["profile"] and data == profile else None)
            self.assertEqual(fresh["candidate_us"], 8)
