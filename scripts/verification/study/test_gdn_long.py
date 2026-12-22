"""GDN 长序列清单、状态传递与原始 FP64 参考回放。"""
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import torch
import yaml

if __package__:
    from . import experiment
    from . import gdn_long as study
else:
    import experiment
    import gdn_long as study


ROOT = Path(__file__).resolve().parents[3]


class TestGdnLong(unittest.TestCase):
    def test_manifest_and_ledger(self):
        ledger = ROOT / "scripts/verification/ledger/data/extra-team.json"
        cases = json.loads(ledger.read_bytes())[study.OP]["cases"]
        self.assertEqual(set(study.CASES), {r["name"] for r in cases if "decode" not in r["name"]})
        spec = ROOT / "TileOPs-ascend950/src/tileops/manifest/spec/linear_attention.yaml"
        entry = yaml.safe_load(spec.read_text("utf-8"))[study.OP]
        rows = {r["label"]: r for r in entry["workloads"]}
        for case, cfg in study.CASES.items():
            label, dtype = case.rsplit("-", 1)
            row = rows[label]
            self.assertEqual(cfg["shape"], [row[k] for k in ("B", "S", "H", "K")])
            self.assertEqual((cfg["value_heads"], row["V"]), (row["HV"], row["K"]))
            self.assertEqual(dtype, cfg["dtype"])
            self.assertIn({"T": dtype}, row["dtype_cases"])
            self.assertFalse(any(row.get(k) for k in entry["signature"]["params"]))
            n = cfg["sequences"]
            self.assertEqual(row.get("some", []), [] if n == 1 else ["cu_seqlens", "cu_seqlens_cpu"])
            if n > 1:
                self.assertEqual(row["seq_lens"], f"repeat({row['S'] // n}, {n})")
            self.assertEqual((cfg["chunk_size"], row["S"] % (64 * n)), (64, 0))

    def test_seeds_packed_boundaries_and_state(self):
        for case in ("q35-397b-tp8-2048-float16", "varlen-4x1k-bfloat16", "q35-397b-tp8-4x2048-float16"):
            cfg = study.CASES[case]
            n, hv = cfg["sequences"], cfg["value_heads"]
            # 10 块覆盖首个 8 块窗口之后的状态传递，以及不足一个窗口的尾段。
            with patch.dict(cfg, shape=[1, 640 * n, cfg["shape"][2], 16]):
                previous = None
                for seed in (75, 193):
                    args, expected = study.inputs(case, seed)
                    self.assertEqual(len(args), 5 if n == 1 else 7)
                    self.assertEqual(expected[1].shape, (n, hv, 16, 16))
                    self.assertEqual(expected[1].dtype, torch.float32)
                    if previous is not None:
                        self.assertTrue(all(not torch.equal(x, y) for x, y in zip(previous[:5], args[:5])))
                    previous = args
                    if n > 1:
                        self.assertEqual(study.CPU_INPUTS, (6,))
                        self.assertEqual(args[6].device.type, "cpu")
                        self.assertEqual(args[6].dtype, torch.int64)
                        self.assertNotEqual(args[6].data_ptr(), args[5].data_ptr())
                        self.assertTrue(torch.equal(args[6], args[5]))
                        self.assertEqual(args[6].tolist(), list(range(0, n * 640 + 1, 640)))
                    original = [x.clone() for x in args]
                    for variant in study.variants(case):
                        fn = study.build(case, variant)
                        study.check(fn(*args), expected)
                        self.assertTrue(all(torch.equal(x, y) for x, y in zip(args, original)))
                        if n > 1:
                            bad = args[5].clone()
                            bad[1] = 0
                            with self.assertRaises(AssertionError):
                                study.check(fn(*args[:5], bad, args[6]), expected)
                            with self.assertRaises(ValueError):
                                fn(*args[:6], bad)

    def test_both_tolerances_and_normalized_error(self):
        for dtype, tol in ((torch.float16, 1e-3), (torch.bfloat16, 1.6e-2)):
            tiny = torch.full((8,), 1e-5)
            expected = tiny.to(dtype), tiny
            for index in (0, 1):
                # 小值清零通过绝对误差检查，须由独立的能量检查拦截。
                bad = list(expected)
                bad[index] = torch.zeros_like(bad[index])
                with self.assertRaisesRegex(AssertionError, "normalized"):
                    study.check(tuple(bad), expected)
                # 大值中的单个异常仍需通过逐元素检查。
                expected_large = torch.ones(32, dtype=dtype), torch.ones(32)
                bad = [x.clone() for x in expected_large]
                bad[index][0] += tol * 4
                with self.assertRaises(AssertionError):
                    study.check(tuple(bad), expected_large)

    def test_device_inputs_preserves_independent_cpu_offsets(self):
        fields = tuple(torch.ones(1) for _ in range(5))
        offsets = torch.arange(5, dtype=torch.int64) * 2048
        host = offsets.clone()
        with patch.object(torch.Tensor, "npu", lambda x: x.to("meta"), create=True):
            dense = experiment.device_inputs(study, fields)
            packed = experiment.device_inputs(study, (*fields, offsets, host))
        self.assertEqual([x.device.type for x in dense], ["meta"] * 5)
        self.assertEqual([x.device.type for x in packed], ["meta"] * 6 + ["cpu"])
        self.assertTrue(torch.equal(packed[6], host))
        self.assertNotEqual(packed[6].data_ptr(), host.data_ptr())


def replay():
    """直接执行时，以同种子对照上游 GDNFwdCall 的全规格输入、参考和验证器。"""
    import sys
    from time import perf_counter

    tree = ROOT / "TileOPs-ascend950"
    sys.path[:0] = [str(tree / "src"), str(tree)]
    from tileops.manifest import load_adts, load_manifest
    from tileops.manifest.workload import entry_plan, instantiate
    from workloads.linear_attention.gdn import GDNFwdCall

    torch.set_num_threads(min(4, torch.get_num_threads()))
    entry = load_manifest()[study.OP]
    plan = entry_plan(study.OP, entry, load_adts(), resolve=False)
    rows = {row["label"]: row for row in entry["workloads"]}
    for case in study.CASES:
        label, dtype = case.rsplit("-", 1)
        ref = GDNFwdCall(instantiate(plan, rows[label], {"T": dtype}), device="cpu")
        for seed in (75, 193):
            start = perf_counter()
            args, expected = study.inputs(case, seed)
            torch.manual_seed(seed)
            full = ref.gen_inputs()
            actual_inputs = tuple(x for x in full if x is not None)
            assert all(torch.equal(a, b) for a, b in zip(args, actual_inputs, strict=True))
            args = actual_inputs
            target = ref.ref_program(*full)
            assert all(torch.equal(a, b) for a, b in zip(expected, target, strict=True))
            rule = ref.verification(*full)
            for variant in study.variants(case):
                out = study.build(case, variant)(*args)
                study.check(out, expected)
                rule.validator(out, target)
            print(case, seed, "matched", round(perf_counter() - start, 3), flush=True)
            del full, args, actual_inputs, expected, target, rule, out


if __name__ == "__main__":
    replay()
