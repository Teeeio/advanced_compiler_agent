"""Add 引导对照的离线流程测试。仅使用合成测量，不访问设备或知识库。"""
from contextlib import nullcontext
import json
from math import prod
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from study import add, add_guided, control, guide_ab
from study.test_control import consume, result


def snapshot():
    jobs = {}
    for pr, module in ((7, "add"), (8, "add_cast")):
        target = dict(pr=pr, head=f"{pr:040x}", modules=[module], hashes=control.hashes([module]))
        for job in control.plan(target, "private-author", "t1"):
            if job["case"] in add_guided.CASES and not (pr == 7 and job["case"].endswith("bf16")):
                jobs[job["id"]] = job
    consume(jobs, [result(j) for j in jobs.values()])
    return dict(jobs=list(jobs.values()), facts=control.publish(jobs))


class GuideABTest(unittest.TestCase):
    def setUp(self):
        self.snapshot = snapshot()
        self.plan = guide_ab.prepare(self.snapshot)
        self.case = self.plan["cases"][0]

    def test_plan_uses_only_published_sources(self):
        self.snapshot["facts"][0]["statement"] = "https://private.invalid/host"
        self.assertEqual(guide_ab.prepare(self.snapshot), self.plan)
        self.assertNotIn("private", json.dumps(self.plan))
        self.assertEqual(len(self.plan["cases"]), 6)
        self.assertEqual(len({s for c in self.plan["cases"] for s in c["seeds"]}), 18)
        for c in self.plan["cases"]:
            self.assertEqual(c["blind"], [2048, 4096, 1024])
            self.assertEqual(c["guided"], [2048, 4096, 8192])
            self.assertNotIn(prod(c["shape"]), [prod(r["shape"]) for r in add.CASES.values()])
            self.assertEqual(len(self.plan["sources"][c["dtype"]]["measurements"]), 2)
        for field, value in (("kb_status", "superseded"), ("cpu_check", "failed"),
                             ("candidate_samples", [15] * 6), ("sha256", "unreviewed")):
            with patch.dict(self.snapshot["jobs"][0], {field: value}), self.assertRaises(ValueError):
                guide_ab.prepare(self.snapshot)
        self.snapshot["facts"].pop()
        with self.assertRaises(ValueError):
            guide_ab.prepare(self.snapshot)

    def test_equal_budget_and_locked_selection(self):
        rank, check, final = self.case["seeds"]
        visits = []

        def probe(width, seed, record):
            visits.append((width, seed))
            # 留出输入的实际次序反转，应报告盲搜更快，不能重选或抹除失败。
            return lambda: width if seed == final else 16384 // width

        row = guide_ab.compare(self.case, probe)
        for name, picked in (("blind", 4096), ("guided", 8192)):
            self.assertEqual(row[name]["selected"], picked)
            self.assertEqual([len(t["rank_us"]) for t in row[name]["trials"]], [3] * 3)
            self.assertEqual([len(x) for x in row[name]["recheck"]["samples_us"]], [6, 6])
        self.assertEqual([w for w, s in visits if s == rank], self.case["blind"] + self.case["guided"])
        self.assertEqual([w for w, s in visits if s == check], [2048, 4096, 2048, 8192])
        self.assertEqual(visits[-2:], [(4096, final), (8192, final)])
        self.assertEqual(row["outcome"], "blind_faster")
        self.assertEqual(row["speedup"], .5)
        reverse = dict(self.case, order=["guided", "blind"])
        self.assertEqual(guide_ab.compare(reverse, probe)["speedup"], .5)

    def test_failure_fallback_and_same_choice(self):
        def fail_large(width, seed, record):
            if width == 8192:
                raise RuntimeError("sensitive data")
            return lambda: 16384 // width

        row = guide_ab.compare(self.case, fail_large)
        self.assertEqual(row["guided"]["trials"][-1]["error"], "RuntimeError")
        self.assertNotIn("sensitive", json.dumps(row))
        self.assertEqual(row["outcome"], "same_choice")
        self.assertEqual(row["speedup"], 1.)

        def fail_check(width, seed, record):
            if width == 8192 and seed == self.case["seeds"][1]:
                raise AssertionError
            return lambda: 16384 // width

        row = guide_ab.compare(self.case, fail_check)
        self.assertEqual(row["guided"]["selected"], 2048)
        self.assertEqual(row["guided"]["status"], "fallback")
        self.assertEqual(row["guided"]["recheck"]["error"], "AssertionError")
        row = guide_ab.compare(self.case, lambda w, s, r: lambda: 1 / (w - 2048))
        self.assertEqual(row["outcome"], "failed")
        self.assertNotIn("speedup", row)

    def test_abba_and_mixed_pairs(self):
        order = []
        guide_ab.paired({}, lambda: order.append("a"), lambda: order.append("b"))
        self.assertEqual("".join(order), "abba" * 3)

        def noisy(width, seed, record):
            if seed == self.case["seeds"][2] and width == 8192:
                return iter([2, 2, 8, 2, 2, 2]).__next__
            return lambda: 16384 // width

        self.assertEqual(guide_ab.compare(self.case, noisy)["outcome"], "inconclusive")

    def test_cpu_dsl_layout_and_rounding(self):
        class Rows:
            def __init__(self, value):
                self.value = value

            def __getitem__(self, index):
                row, col = index
                return self.value[row:row + 1, col:]

        def emulate(body):
            def run(x, y):
                nonlocal lane
                out = torch.full_like(x, torch.nan)
                for lane in range(len(out)):
                    body(Rows(x), Rows(y), Rows(out))
                return out
            return run

        lane = 0
        language = SimpleNamespace(
            Tensor=lambda shape, kind: (shape, kind), prim_func=emulate,
            Kernel=lambda n, is_npu: nullcontext(divmod(lane, 2)), Scope=lambda _: nullcontext(),
            alloc_ub=lambda shape, kind: torch.empty(shape, dtype=getattr(torch, kind)),
            copy=lambda src, dst: dst.copy_(src), barrier_all=lambda: None,
            tile=SimpleNamespace(cast=lambda dst, src, mode, n: dst.copy_(src),
                                 add=lambda dst, x, y: torch.add(x, y, out=dst)),
        )
        tl = SimpleNamespace(jit=lambda out_idx: lambda factory: factory, language=language)
        shape = (4, 4096)
        with patch.dict(sys.modules, {"tilelang": tl, "tilelang.language": language}):
            for kind in guide_ab.TYPES:
                a, b = (torch.randn(shape, dtype=getattr(torch, kind)) for _ in range(2))
                for width in (1024, 2048, 4096, 8192):
                    add.check(guide_ab.compile_add(shape, kind, width)(a, b), a + b)
