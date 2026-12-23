"""Offline tests using synthetic GitHub additions, NPU events and a temporary ledger."""

import hashlib
import json
import math
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import pilot


ADD, RMS = "AddFwdOp", "RMSNormFwdOp"
OPEN = "?state=open&per_page=100"
ENV = ("x86_64 Python=3.11.15 torch=2.10.0+cpu torch_npu=2.10.0 tilelang=0.1.4 "
       "devices=1 CANN=9.0.0 seed=75 NPU-Event-us warmup=3 ABBAx3 calls=10")
METHODS = {"test-only": "Synthetic cross-task method"}


def addition(path, text):
    raw = text.encode()
    lines = text.splitlines()
    return dict(filename=path, status="added", additions=len(lines),
                patch=f"@@ -0,0 +1,{len(lines)} @@\n" + "\n".join("+" + s for s in lines),
                sha=hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest())


def report(*jobs):
    rows = [dict(id=j["id"], head=j["head"], sha256=j["sha256"], cpu_check="passed",
                 baseline_samples=[10, 11, 12, 13, 14, 15], candidate_samples=[8] * 6, error="")
            for j in jobs]
    return dict(device=pilot.DEVICE, environment=ENV, results=rows)


class PilotTest(unittest.TestCase):
    def setUp(self):
        self.state = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (self.state / "inbox").mkdir()
        (self.state / "sources").mkdir()
        pilot.write(self.state / "trusted.json", {"authors": [42]})
        self.api = {OPEN: []}
        self.github = self.enterContext(patch.object(pilot, "github", side_effect=self.api.__getitem__))
        self.enterContext(patch.dict(pilot.CATALOG))
        self.jobs = {}

    def pull(self, number=1, op=ADD):
        source = f"# {op}\nraise AssertionError('PR code must never run on the host')\n"
        digest = hashlib.sha256(source.encode()).hexdigest()
        pilot.CATALOG[op] = dict(pilot.CATALOG[op], sha256=digest, method="test-only")
        pr = dict(number=number, draft=False, user=dict(id=42, login="dev"), base=dict(ref="team"),
                  head=dict(ref=f"feat/op-{op}-test", sha=f"{number:040x}", repo=dict(full_name=pilot.REPO)))
        root = f"operators/{op}/experiments/demo/"
        request = dict(op=op, case=pilot.CASES[op], device=pilot.DEVICE, protocol=pilot.PROTOCOL, sha256=digest)
        experience = dict(status="pending_validation", hypothesis="H", action="A", scope="S",
                          observation="O", risks="R", next_test="N")
        self.api[OPEN].append(pr)
        self.api[f"/{number}"] = pr
        self.api[f"/{number}/files"] = [
            addition(root + "candidate.py", source),
            addition(root + "experience.yaml", json.dumps(experience) + "\n"),
            addition(root + "request.json", json.dumps(request) + "\n"),
        ]
        return pr

    def queue(self, *ops):
        for n, op in enumerate(ops, 1):
            self.pull(n, op)
        pilot.refresh(self.state, self.jobs, [42], "t1")
        self.assertEqual([j["status"] for j in self.jobs.values()], ["queued"] * len(ops))
        return list(self.jobs.values())

    def test_long_workloads_claim_one_complete_group_at_a_time(self):
        c = pilot.control
        target = dict(pr=20, head="b" * 40, modules=list(c.LONG_GROUP), hashes=c.hashes(c.LONG_GROUP))
        jobs = {j["id"]: j for j in c.plan(target, "dev", "now")}
        self.assertEqual(len(jobs), 210)
        self.assertEqual(len({(j["op"], j["case"]) for j in jobs.values()}), 207)
        self.assertTrue(all(j["calls"] == 1 for j in jobs.values()))
        leases = {"mla_varlen_bwd": 4, "moe_grouped_up": 2, "moe_expert_xl": 2, "moe_indexed_xl": 2,
                  "moe_fused_experts_xl": 2, "moe_routed_xl": 2, "moe_routed_shared_xl": 4,
                  "moe_kimi_shared_xl": 7, "lightning_index_fp8": 3}
        groups = [group for group in c.LONG_GROUPS for _ in range(leases.get(group[0], 1))]
        for group in groups:
            with tempfile.TemporaryDirectory() as folder:
                script = pilot.prepare(Path(folder), jobs, "https://example.invalid")
                compile(script, "worker", "exec")
                lease = json.loads((Path(folder) / "worker.json").read_text())
                self.assertEqual({j["module"] for j in lease["jobs"]}, set(group))
                if group[0] in c.LEASE_LIMIT:
                    self.assertLessEqual(len(lease["jobs"]), c.LEASE_LIMIT[group[0]])
                for j in lease["jobs"]:
                    self.assertEqual(jobs[j["id"]]["status"], "queued")
                    jobs[j["id"]]["status"] = "verified"
        self.assertTrue(all(j["status"] == "verified" for j in jobs.values()))

    def test_rms_guidance_needs_live_published_facts_per_dtype(self):
        from study.test_control import ENV as study_env, result
        pr = self.pull(35)
        pr.update(state="open", base=dict(ref="feat/910-agent-dba"))
        modules = ["rms_writeback", "rms_transfer"]
        pilot.write(self.state / "study-target-35.json",
                    dict(pr=35, head=pr["head"]["sha"], modules=modules, hashes=pilot.control.hashes(modules)))
        jobs = pilot.sync(self.state)
        queued = [j for j in jobs.values() if j["status"] == "queued"]
        self.assertEqual(len(queued), 4)
        self.assertTrue(all(j["module"] == "rms_writeback" for j in queued))
        with tempfile.TemporaryDirectory() as folder:
            script = pilot.prepare(Path(folder), jobs, "https://example.invalid")
            compile(script, "worker", "exec")
            wire = json.loads((Path(folder) / "worker.json").read_bytes())["jobs"]
            self.assertEqual(len(wire), 4)
            self.assertTrue(all(j["repeat"] for j in wire))
        rows = []
        for j in queued:
            row = result(j)
            if j["case"] != "llama-8b-prefill-float16":
                row["study"]["audit"] = dict(seed=389, runner=j["experiment_sha"], postcheck=True)
            rows.append(row)
        pilot.write(self.state / "inbox/first.json", dict(device=pilot.DEVICE, environment=study_env, results=rows))
        first = pilot.sync(self.state)
        self.assertEqual(sum(j["status"] == "failed" for j in first.values()), 1)
        self.assertEqual(sum(j["status"] == "blocked" for j in first.values()), 2)
        facts = json.loads((self.state / "verification.json").read_bytes())["facts"]
        strategies = [f for f in facts if f["kind"] == "strategy"]
        self.assertEqual(len(strategies), 2)
        self.assertEqual(len({tuple(f["evidence"]) for f in strategies}), 1)
        ready, = [j for j in pilot.sync(self.state).values() if j["status"] == "queued"]
        self.assertEqual(ready["case"], "llama-405b-prefill-bfloat16")
        self.assertIn(ready["guided_by"], {f["id"] for f in strategies})
        # A repeat that slows down invalidates the strategy before a queued holdout is issued.
        rerun = self.pull(36)
        rerun.update(state="open", base=dict(ref="team"), draft=False)
        repeat = {"rms_writeback": ["llama-8b-prefill-bfloat16"]}
        pilot.write(self.state / "study-target-36.json", dict(pr=36, head=rerun["head"]["sha"],
                    modules=list(repeat), hashes=pilot.control.hashes(repeat), repeat=repeat))
        self.api[OPEN].remove(rerun)
        rerun.update(merged=True, state="closed")
        job, = [j for j in pilot.sync(self.state).values() if j["pr"] == 36]
        row = result(job)
        row["study"]["audit"] = dict(seed=389, runner=job["experiment_sha"], postcheck=True)
        row["candidate_samples"][0] = 20
        pilot.write(self.state / "inbox/rerun.json", dict(device=pilot.DEVICE, environment=study_env, results=[row]))
        blocked = pilot.sync(self.state)[ready["id"]]
        self.assertEqual(blocked["status"], "blocked")
        self.assertNotIn("guided_by", blocked)
        self.assertFalse(any(f["kind"] == "strategy" for f in json.loads(
            (self.state / "verification.json").read_bytes())["facts"]))

    def test_stacked_studies_share_one_poll_and_keep_distinct_commits(self):
        for n, base in [(7, "feat/verification-pilot"), (8, "feat/idle-tuning-910")]:
            pr = self.pull(n)
            pr.update(state="open", base=dict(ref=base))
            modules = ["add"] if n == 7 else ["add_cast"]
            pilot.write(self.state / f"study-target-{n}.json",
                        dict(pr=n, head=pr["head"]["sha"], modules=modules, hashes=pilot.control.hashes(modules)))
        with patch("builtins.print"):
            jobs = pilot.sync(self.state)
            self.github.assert_called_once_with(OPEN)
            self.assertEqual(len(jobs), 15)
            self.api[OPEN].pop()
            self.api["/8"].update(state="closed", merged=False)
            jobs = pilot.sync(self.state)
            self.assertEqual([j["pr"] for j in jobs.values() if j["status"] == "superseded"], [8] * 3)

    def test_sync_deduplicates_and_retracts_on_update_and_close(self):
        pr = self.pull()
        with patch("builtins.print"):
            old, = pilot.sync(self.state).values()
            pilot.write(self.state / "inbox/one.json", report(old))
            pilot.sync(self.state)
            ledger = self.state / "verification.json"
            first = json.loads(ledger.read_text(encoding="utf8"))
            self.assertEqual(len(first["facts"]), 1)
            self.assertTrue((self.state / "archive/one.json").exists())
            self.github.reset_mock()
            pilot.sync(self.state)
            self.github.assert_called_once_with(OPEN)
            self.assertEqual(json.loads(ledger.read_text(encoding="utf8")), first)
            pr["head"]["sha"] = "b" * 40
            old, new = pilot.sync(self.state).values()
            self.assertEqual((old["status"], old["fact_id"], new["status"]), ("superseded", None, "queued"))
            self.assertFalse(json.loads(ledger.read_text(encoding="utf8"))["facts"])
            pilot.write(self.state / "inbox/two.json", report(old, new))
            pilot.sync(self.state)
            fact, = json.loads(ledger.read_text(encoding="utf8"))["facts"]
            self.assertEqual(fact["run_id"], new["id"])
            self.api[OPEN].clear()
            pilot.sync(self.state)
            final = json.loads(ledger.read_text(encoding="utf8"))
            self.assertFalse(final["facts"])
            self.assertTrue(all(j["status"] == "superseded" and not j["fact_id"] for j in final["jobs"]))

    def test_ineligible_pulls_never_fetch_source(self):
        self.pull(1)["user"]["id"] = 7
        self.pull(2)["draft"] = True
        self.pull(3)["head"]["repo"]["full_name"] = "other/repo"
        self.pull(4)["base"]["ref"] = "main"
        self.pull(5)["head"]["ref"] = "feat/other"
        pilot.refresh(self.state, self.jobs, [42], "t1")
        self.github.assert_called_once_with(OPEN)
        self.assertFalse(self.jobs)

    def test_merged_exact_head_retains_verified_measurement(self):
        job, = self.queue(ADD)
        pilot.consume(self.jobs, report(job), "t2")
        self.api["/1"]["merged"] = True
        self.api[OPEN].clear()
        pilot.refresh(self.state, self.jobs, [42], "t3")
        self.assertEqual(len(pilot.publish(self.jobs, METHODS)), 1)

    def test_idle_dispatch_only_for_a_healthy_and_unused_card(self):
        self.queue(ADD)
        target = {"host": "test", "endpoint": "https://test.invalid"}
        card = "| 13  910B2C | OK | 91.1 |\n| No running processes found in NPU 13 |"
        with patch("pilot.subprocess.check_output") as probe, patch("pilot.subprocess.run") as run:
            for bad in ["", card.replace("OK", "Alarm"), card.replace("No running processes", "Processes"),
                        card.replace("910B2C", "950PR"), card + card]:
                probe.return_value = bad
                pilot.dispatch(self.state, self.jobs, target)
            run.assert_not_called()
            self.assertFalse((self.state / "worker.json").exists())
            probe.return_value = card
            pilot.dispatch(self.state, self.jobs, target)
            pilot.dispatch(self.state, self.jobs, target)
            run.assert_called_once()
            code = run.call_args.kwargs["input"]
            compile(code, "worker", "exec")
            self.assertNotIn(b"PR code must never run", code)
            self.assertTrue((self.state / "worker.json").exists())

    def test_head_moved_during_inspection(self):
        self.pull()
        self.api["/1"] = {"head": {"sha": "a" * 40}}
        pilot.refresh(self.state, self.jobs, [42], "t1")
        self.assertFalse(self.jobs)
        self.assertFalse(list((self.state / "sources").iterdir()))

    def test_file_allowlist_and_integrity(self):
        self.pull()
        files = self.api["/1/files"]
        code, exp, req = files
        path = code["filename"]
        altered_source = "print('unreviewed')\n"
        altered = addition(path, altered_source)
        request = json.loads(req["patch"].split("\n+")[1])
        proposed = dict(request, sha256=hashlib.sha256(altered_source.encode()).hexdigest())
        # All caller-provided hashes match. Only the maintainer's catalog should reject this.
        untrusted = [altered, exp, addition(req["filename"], json.dumps(proposed) + "\n")]
        bad_request = addition(req["filename"], json.dumps(dict(request, case="other")) + "\n")
        approved = exp["patch"].split("\n+")[1].replace("pending_validation", "published")
        for name, invalid in {
            "extra": files + [addition("other.py", "pass\n")],
            "wrong name": [dict(code, filename=path + ".txt"), exp, req],
            "outside": [dict(code, filename="scripts/candidate.py"), exp, req],
            "modified": [dict(code, status="modified"), exp, req],
            "cut patch": [dict(code, additions=99), exp, req],
            "blob mismatch": [dict(code, sha="0" * 40), exp, req],
            "untrusted code": untrusted,
            "case mismatch": [code, exp, bad_request],
            "self-approved": [code, addition(exp["filename"], approved + "\n"), req],
        }.items():
            with self.subTest(name=name), self.assertRaises(ValueError):
                pilot.read_request(ADD, invalid)
        self.api["/1/files"] = untrusted
        pilot.refresh(self.state, self.jobs, [42], "t1")
        self.assertEqual(next(iter(self.jobs.values()))["status"], "blocked")
        self.assertFalse(list((self.state / "sources").iterdir()))

    def test_stale_duplicate_and_foreign_results(self):
        job, = self.queue(ADD)
        with self.assertRaises(ValueError):
            pilot.consume(self.jobs, dict(report(job), device="Ascend950PR"), "t2")
        for field in ("id", "head", "sha256"):
            stale = report(job)
            stale["results"][0][field] = "wrong"
            pilot.consume(self.jobs, stale, "t2")
            self.assertEqual(job["status"], "queued")
        pilot.consume(self.jobs, report(job), "t3")
        self.assertEqual(job["baseline_us"], 12.5)
        first = deepcopy(job)
        duplicate = report(job)
        duplicate["results"][0]["candidate_samples"] = [100] * 6
        pilot.consume(self.jobs, duplicate, "t4")
        self.assertEqual(job, first)

    def test_failed_or_incomplete_events_never_publish(self):
        job, = self.queue(ADD)
        for bad in [dict(cpu_check="failed"), dict(cpu_check="not_run"), dict(error="timeout"),
                    dict(baseline_samples=[1] * 5), dict(candidate_samples=[1] * 7),
                    *(dict(candidate_samples=[1] * 5 + [v]) for v in (0, -1, True, "1", None, math.inf, math.nan))]:
            with self.subTest(bad=bad):
                jobs = deepcopy(self.jobs)
                payload = report(job)
                payload["results"][0].update(bad)
                pilot.consume(jobs, payload, "t2")
                self.assertEqual(jobs[job["id"]]["status"], "failed")
                self.assertFalse(pilot.publish(jobs, METHODS))

    def test_environment_protocol_and_versions(self):
        job, = self.queue(ADD)
        for token, replacement in [
            ("devices=1", "devices=2"), ("seed=75", "seed=1"), ("ABBAx3", "ABBAx2"),
            ("torch=2.10.0+cpu", "torch=2.9.0"), ("torch_npu=2.10.0", "torch_npu=2.9.0"),
            ("torch=2.10.0+cpu", "torch=2.10.0+cu128"), ("CANN=9.0.0", "CANN=19.0.0"),
            ("tilelang=0.1.4", "tilelang=0.1.3"), ("CANN=9.0.0", "CANN=9.1.0"), ("CANN=9.0.0", ""),
        ]:
            with self.subTest(token=token, replacement=replacement):
                jobs = deepcopy(self.jobs)
                pilot.consume(jobs, dict(report(job), environment=ENV.replace(token, replacement)), "t2")
                self.assertFalse(pilot.publish(jobs, METHODS))
        pilot.consume(self.jobs, dict(report(job), environment=ENV.replace("+cpu", "").replace("9.0.0", "unknown")), "t3")
        self.assertEqual(job["status"], "verified")

    def test_strategy_requires_distinct_tasks_and_approved_method(self):
        jobs = self.queue(ADD, ADD, RMS)
        pilot.consume(self.jobs, report(*jobs[:2]), "t2")
        self.assertEqual([f["kind"] for f in pilot.publish(self.jobs, METHODS)], ["measurement"] * 2)
        pilot.consume(self.jobs, report(jobs[2]), "t3")
        self.assertEqual([f["kind"] for f in pilot.publish(self.jobs, {})], ["measurement"] * 3)
        facts = pilot.publish(self.jobs, METHODS)
        evidence = {f["run_id"] for f in facts if f["kind"] == "measurement"}
        strategies = [f for f in facts if f["kind"] == "strategy"]
        self.assertEqual({f["op"] for f in strategies}, {ADD, RMS})
        for f in strategies:
            self.assertEqual(set(f["evidence"]), evidence)
            self.assertEqual(f["statement"], METHODS["test-only"])

    def test_regression_or_tie_blocks_strategy_but_retains_observation(self):
        jobs = self.queue(ADD, RMS)
        for times in ([30] * 6, [10] + [8] * 5, [11] + [8] * 5):
            with self.subTest(times=times):
                snapshot = deepcopy(self.jobs)
                payload = report(*jobs)
                payload["results"][1]["candidate_samples"] = times
                pilot.consume(snapshot, payload, "t2")
                self.assertEqual([f["kind"] for f in pilot.publish(snapshot, METHODS)], ["measurement"] * 2)
                self.assertEqual(snapshot[jobs[1]["id"]]["candidate_samples"], times)


if __name__ == "__main__":
    unittest.main()
