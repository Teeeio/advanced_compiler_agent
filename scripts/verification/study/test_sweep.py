"""The NPU itself is not needed for scheduling and tuple gate checks."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from study import add_guided, control, experiment
from study.test_control import consume, result


MODULES = ["topp_stable", "ssd", "hadamard", "topk", "merge", "add_guided", "add_channel"]


class SweepTest(unittest.TestCase):
    def test_sampling_requires_both_probes_before_timing(self):
        from study.sampling_gate import with_distribution
        names = ["sampling_chain", "lightning_index", "mla_varlen"]
        target = dict(pr=18, head="d" * 40, modules=names, hashes=control.hashes(names))
        self.assertEqual(set(target["hashes"]), {*names, "sampling_gate", "experiment"})
        jobs = control.plan(target, "test", "now")
        self.assertEqual(len(jobs), 14)
        self.assertTrue(all(j["calls"] == 1 for j in jobs))
        self.assertCountEqual([j["module"] for j in jobs if j["profile"]], names)
        validate = with_distribution(lambda mod, fn, args, inputs, ref: mod.check(fn(*args), ref))
        fn = lambda x: x + 1
        ordinary = SimpleNamespace(check=Mock())
        validate(ordinary, fn, (1,), (1,), 2)
        ordinary.check.assert_called_once_with(2, 2)
        chain = SimpleNamespace(check=Mock(), probe=Mock(side_effect=AssertionError("distribution")))
        with self.assertRaisesRegex(AssertionError, "distribution"):
            validate(chain, fn, (2,), (2,), 3)
        chain.check.assert_called_once_with(3, 3, (2,))
        chain.probe.assert_called_once_with(fn, (2,))
        chain.check.side_effect = AssertionError("support")
        with self.assertRaisesRegex(AssertionError, "support"):
            validate(chain, fn, (2,), (2,), 4)
        self.assertEqual(chain.probe.call_count, 1)

    def test_backward_and_sparse_plan(self):
        names = ["kda_forward", "nsa_forward", "nsa_compressed", "gqa_bwd", "mla_dense_bwd",
                 "gla_chunk_bwd", "delta_chunk_bwd", "selective_scan", "dsa_dense", "nsa_topk"]
        target = dict(pr=17, head="c" * 40, modules=names, hashes=control.hashes(names))
        self.assertEqual(set(target["hashes"]), {*names, "gla_chunk", "experiment"})
        rows = control.plan(target, "test", "now")
        self.assertEqual(len(rows), 64)
        self.assertEqual(len({(j["op"], j["case"]) for j in rows}), 64)
        self.assertCountEqual([j["module"] for j in rows if j["profile"]], names)
        for j in rows:
            if j["module"] in ("gla_chunk_bwd", "delta_chunk_bwd", "mla_dense_bwd", "dsa_dense"):
                self.assertEqual(j["calls"], 1)

    def test_transfer_rejects_partial_and_mixed_cohorts(self):
        names = ["mla_decode", "mha_decode", "chunk_scan", "fft_c2c"]
        target = dict(pr=16, head="a" * 40, modules=names, hashes=control.hashes(names))
        jobs = {j["id"]: j for j in control.plan(target, "test", "now")}
        consume(jobs, [result(j) for j in jobs.values()])

        def evidence():
            return {tuple(f["evidence"]) for f in control.publish(jobs) if f["kind"] == "strategy"}

        # Two MLA dtypes, two SSD dtypes, one MHA and one FFT.
        self.assertEqual(len(evidence()), 6)
        row = next(j for j in jobs.values() if j["module"] == "fft_c2c")
        del jobs[row["id"]]
        self.assertEqual(len(evidence()), 5)
        jobs[row["id"]] = row
        row["status"] = "failed"
        self.assertEqual(len(evidence()), 5)
        row["status"] = "verified"
        row["study"]["selected"] = row["study"]["baseline"]
        self.assertEqual(len(evidence()), 5)

    def test_attention_and_recurrent_plan(self):
        names = ["state_passing_fix", "recurrent_native", "moe_topk_tile", "merge_tile", "hadamard_tile",
                 "conv2d", "mhc_pre", "causal_conv", "engram_conv", "delta_recurrent", "gla_recurrent",
                 "gdn_decode", "gqa_dense", "gqa_lse", "chunk_state_tile"]
        target = dict(pr=15, head="a" * 40, modules=names, hashes=control.hashes(names))
        self.assertEqual(set(target["hashes"]), {*names, "state_passing", "recurrent", "moe_topk",
                                                 "merge", "hadamard", "experiment"})
        batch = control.plan(target, "test", "now")
        self.assertEqual(len(batch), 140)
        self.assertEqual(len({(j["op"], j["case"]) for j in batch}), 140)
        self.assertCountEqual([j["module"] for j in batch if j["profile"]], names)
        compile(control.prepare(batch, "https://example.invalid", "fake"), "worker", "exec")

    def test_portability_plan(self):
        names = ["rms_native", "mhc_post_native", "state_passing_native", "kv_mla", "kv_gather",
                 "kv_write", "moe_pre", "moe_align", "moe_topk", "moe_shared"]
        target = dict(pr=14, head="a" * 40, modules=names, hashes=control.hashes(names))
        self.assertEqual(set(target["hashes"]), {*names, "rms", "mhc_post", "state_passing", "experiment"})
        batch = control.plan(target, "test", "now")
        self.assertEqual(len(batch), 80)
        self.assertEqual(len({(j["op"], j["case"]) for j in batch}), 80)
        self.assertCountEqual([j["module"] for j in batch if j["profile"]], names)
        compile(control.prepare(batch, "https://example.invalid", "fake"), "worker", "exec")

    def test_hybrid_and_ssd_plan(self):
        names = ["rms_tile", "minp_tile", "state_passing", "coupling"]
        target = dict(pr=12, head="a" * 40, modules=names, hashes=control.hashes(names))
        self.assertEqual(set(target["hashes"]), {*names, "rms", "minp", "experiment"})
        batch = control.plan(target, "test", "now")
        self.assertEqual(len(batch), 22)
        self.assertEqual(len({(j["op"], j["case"]) for j in batch}), 22)
        self.assertCountEqual([j["module"] for j in batch if j["profile"]], names)
        compile(control.prepare(batch, "https://example.invalid", "fake"), "worker", "exec")
        jobs = {j["id"]: j for j in batch}
        consume(jobs, [result(j) for j in batch])
        self.assertEqual(sum(j["study"]["kind"] == "TileLang 混合" for j in batch), 13)
        self.assertTrue(all(f["kind"] == "measurement" for f in control.publish(jobs)))

    def test_reductions_and_new_families(self):
        names = ["amax_tile", "topp_tile", "gemm", "conv_update", "recurrent",
                 "topktopp", "mhc_post", "postpermute"]
        target = dict(pr=11, head="b" * 40, modules=names, hashes=control.hashes(names))
        batch = control.plan(target, "test", "now")
        self.assertEqual(len({(j["op"], j["case"]) for j in batch}), 60)
        self.assertCountEqual([j["module"] for j in batch if j["profile"]], names)
        self.assertTrue({"amax", "topk", "topp", "topp_stable"} <= target["hashes"].keys())
        compile(control.prepare(batch, "https://example.invalid", "fake"), "worker", "exec")
        jobs = {j["id"]: j for j in batch if j["module"] == "topp_tile" and j["case"].endswith("-bf16")}
        rows = [result(j) for j in jobs.values()]
        consume(jobs, rows)
        self.assertTrue(all(j["study"]["kind"] == "TileLang 混合" for j in jobs.values()))
        self.assertEqual(len([f for f in control.publish(jobs) if f["kind"] == "strategy"]), len(rows))
        next(iter(jobs.values()))["status"] = "failed"
        self.assertFalse(any(f["kind"] == "strategy" for f in control.publish(jobs)))

    def test_schedule(self):
        target = dict(head="a" * 40, pr=10, hashes=control.hashes(MODULES), modules=MODULES)
        batch = control.plan(target, "test", "now")
        ledger = Path(__file__).resolve().parents[1] / "ledger/data"
        by_op = json.loads((ledger / "base.json").read_text("utf-8"))["byOp"]
        for name in ("extra-team", "extra-cases"):
            by_op.update(json.loads((ledger / f"{name}.json").read_text("utf-8")))
        self.assertEqual(len({(j["op"], j["case"]) for j in batch}), 44)
        for j in batch:
            self.assertIn(j["case"], {item["name"] for item in by_op[j["op"]]["cases"]})
        self.assertCountEqual([j["module"] for j in batch if j["profile"]], MODULES)
        self.assertTrue({"add", "add_cast", "topp", "toolchain"} <= target["hashes"].keys())
        compile(control.prepare(batch, "https://example.invalid", "fake"), "worker", "exec")

    def test_multiple_outputs(self):
        def output(dtype):
            return SimpleNamespace(device=SimpleNamespace(type="npu"), shape=(4,), dtype=dtype, cpu=lambda: dtype)
        dt, prefix = output("float16"), output("float32")
        mod = Mock()
        experiment.validate(mod, lambda: (dt, prefix), (), (), (dt, prefix))
        mod.check.assert_called_once_with(("float16", "float32"), (dt, prefix))
        for wrong in (dt, (dt,), (dt, dt), (prefix, dt), (dt, prefix, prefix)):
            with self.assertRaises(ValueError):
                experiment.validate(mod, lambda: wrong, (), (), (dt, prefix))

    def test_guidance_tracks_published_evidence(self):
        state = Path(self.enterContext(tempfile.TemporaryDirectory()))
        prs, jobs = {}, {}
        for number, name in [(7, "add"), (8, "add_cast"), (10, "add_guided")]:
            head = f"{number:040x}"
            pr = dict(state="open", draft=False, merged=False, user=dict(id=7, login="dev"),
                      base=dict(ref="docs/910-study-evidence"),
                      head=dict(sha=head, repo=dict(full_name="Teeeio/advanced_compiler_agent")))
            prs[f"/{number}"] = pr
            target = dict(pr=number, head=head, modules=[name], hashes=control.hashes([name]))
            (state / f"study-target-{number}.json").write_text(json.dumps(target))
        control.refresh(state, jobs, [7], "1", prs.__getitem__)
        guided = [j for j in jobs.values() if j["module"] == "add_guided"]
        self.assertEqual(len(guided), 6)
        self.assertEqual({j["status"] for j in guided}, {"blocked"})
        rows = [result(j) for j in jobs.values() if j["module"] != "add_guided"
                and j["case"] in add_guided.CASES and not (j["module"] == "add" and j["case"].endswith("bf16"))]
        consume(jobs, rows)
        control.refresh(state, jobs, [7], "2", prs.__getitem__)
        self.assertEqual({j["status"] for j in guided}, {"queued"})
        self.assertEqual(len({j["guided_by"] for j in guided}), 6)
        prs["/8"]["state"] = "closed"
        control.refresh(state, jobs, [7], "3", prs.__getitem__)
        self.assertEqual({j["case"] for j in guided if j["status"] == "blocked"},
                         {k for k in add_guided.CASES if k.endswith("bf16")})
