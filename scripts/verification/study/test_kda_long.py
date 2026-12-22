"""KDA 长规格的清单、输入位置、归一误差和上游 CPU 回放。"""
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import torch
import yaml

if __package__:
    from . import experiment, kda_long, kda_long_large, kda_long_packed, kda_long_xl
else:
    import experiment, kda_long, kda_long_large, kda_long_packed, kda_long_xl


ROOT = Path(__file__).resolve().parents[3]
MODULES = kda_long, kda_long_packed, kda_long_large, kda_long_xl


class TestKdaLong(unittest.TestCase):
    def test_manifest_and_ledger(self):
        ledger = ROOT / "scripts/verification/ledger/data/extra-cases.json"
        cases = json.loads(ledger.read_bytes())[kda_long.OP]["cases"]
        names = [case for mod in MODULES for case in mod.CASES]
        self.assertCountEqual(names, [r["name"] for r in cases if "-decode-" not in r["name"]])
        self.assertEqual(len(names), 20)
        spec = ROOT / "TileOPs-ascend950/src/tileops/manifest/spec/linear_attention.yaml"
        entry = yaml.safe_load(spec.read_text("utf-8"))[kda_long.OP]
        rows = {row["label"]: row for row in entry["workloads"]}
        for case in names:
            label, dtype = case.rsplit("-", 1)
            cfg, row = kda_long.ALL_CASES[case], rows[label]
            self.assertEqual(cfg["shape"], [row[k] for k in ("B", "S", "H", "K")])
            self.assertEqual((row["HV"], row["V"]), (row["H"], row["K"]))
            self.assertEqual(dtype, cfg["dtype"])
            self.assertIn({"T": dtype}, row["dtype_cases"])
            self.assertTrue(row["use_qk_l2norm_in_kernel"])
            self.assertEqual(bool(row.get("use_gate_in_kernel")), bool(cfg.get("raw_gate")))
            for key in ("scale", "lower_bound", "use_beta_sigmoid_in_kernel", "state_v_first", "allow_neg_eigval"):
                self.assertFalse(row.get(key))
            some = ["dt_bias"] if cfg.get("raw_gate") else []
            if "lengths" in cfg:
                lengths = cfg["lengths"]
                self.assertEqual(sum(lengths), row["S"])
                self.assertTrue(all(x % 64 == 0 for x in lengths))
                self.assertEqual(row["seq_lens"], lengths if len(set(lengths)) > 1
                                 else f"repeat({lengths[0]}, {len(lengths)})")
                some = ["cu_seqlens", "cu_seqlens_cpu"] if cfg["cpu_offsets"] else ["cu_seqlens"]
            self.assertEqual(row.get("some", []), some)

    def test_boundaries_inputs_and_query_control(self):
        for mod, case, lengths in (
            (kda_long, "kda-tp8-4096-bfloat16", [640]),
            (kda_long, "kda-tp1-raw-gate-4096-bfloat16", [320]),
            (kda_long_packed, "kda-tp1-4x1024-float16", [128] * 4),
            (kda_long_packed, "kda-tp8-1024-7168-bfloat16", [64, 640]),
            (kda_long_large, "kda-tp1-4x8192-bfloat16", [128] * 4),
            (kda_long_xl, "kda-tp1-16x8192-bfloat16", [64] * 16),
        ):
            cfg = mod.CASES[case]
            changes = {"shape": [1, sum(lengths), 2, 16]}
            if len(lengths) > 1:
                changes["lengths"] = lengths
            with self.subTest(case=case), patch.dict(cfg, changes):
                first, _ = mod.inputs(case, 75)
                args, expected = mod.inputs(case, 193)
                self.assertTrue(all(not torch.equal(x, y) for x, y in zip(first[:5], args[:5])))
                self.assertEqual(expected[1].shape, (len(lengths), 2, 16, 16))
                self.assertEqual(expected[1].dtype, torch.float32)
                if cfg.get("raw_gate"):
                    self.assertEqual([x.shape for x in args[5:]], [(2,), (32,)])
                if len(lengths) > 1:
                    self.assertEqual(args[5].dtype, torch.int64)
                    self.assertEqual(args[5].tolist(), torch.tensor([0, *lengths]).cumsum(0).tolist())
                    self.assertEqual(len(args), 7 if cfg["cpu_offsets"] else 6)
                with patch.object(torch.Tensor, "npu", lambda x: x.to("meta"), create=True):
                    moved = experiment.device_inputs(mod, args)
                devices = ["meta"] * len(args)
                if cfg.get("cpu_offsets"):
                    devices[6] = "cpu"
                    self.assertTrue(torch.equal(moved[6], args[5]))
                    self.assertNotEqual(moved[6].data_ptr(), args[6].data_ptr())
                self.assertEqual([x.device.type for x in moved], devices)
                saved = [x.clone() for x in args]
                for variant in mod.variants(case):
                    fn = mod.build(case, variant)
                    out = fn(*args)
                    mod.check(out, expected)
                    self.assertTrue(all(torch.equal(x, y) for x, y in zip(saved, args, strict=True)))
                    control = fn(torch.zeros_like(args[0]), *args[1:])
                    self.assertTrue(torch.equal(control[1], out[1]))
                    self.assertFalse(torch.count_nonzero(control[0]))
                    with self.assertRaises(AssertionError):
                        mod.check(control, expected)

    def test_output_and_state_budgets(self):
        for dtype, tol in ((torch.bfloat16, 1.6e-2), (torch.float16, 2e-3)):
            for index in (0, 1):
                ref = torch.full((32,), 1e-4, dtype=dtype), torch.full((32,), 1e-4)
                bad = list(ref)
                bad[index] = torch.zeros_like(ref[index])
                with self.assertRaisesRegex(AssertionError, "normalized"):
                    kda_long.check(bad, ref)
                ref = torch.ones(32, dtype=dtype), torch.ones(32)
                bad = [x.clone() for x in ref]
                bad[index][0] += tol * 4
                with self.assertRaises(AssertionError):
                    kda_long.check(bad, ref)


def replay(case, seed):
    """按指定原始 case 和种子逐位比对 KDAFwdCall，并验证查询清零负例。"""
    import sys
    from time import perf_counter

    tree = ROOT / "TileOPs-ascend950"
    sys.path[:0] = [str(tree / "src"), str(tree)]
    from tileops.manifest import load_adts, load_manifest
    from tileops.manifest.workload import entry_plan, instantiate
    from workloads.linear_attention.kda import KDAFwdCall

    label, dtype = case.rsplit("-", 1)
    entry = load_manifest()[kda_long.OP]
    plan = entry_plan(kda_long.OP, entry, load_adts(), resolve=False)
    row = next(row for row in entry["workloads"] if row["label"] == label)
    ref = KDAFwdCall(instantiate(plan, row, {"T": dtype}), device="cpu")
    mod = next(m for m in MODULES if case in m.CASES)
    start = perf_counter()
    args, expected = mod.inputs(case, seed)
    ref_seconds = perf_counter() - start
    torch.manual_seed(seed)
    full = ref.gen_inputs()
    original = tuple(x for x in full if x is not None)
    assert all(torch.equal(a, b) for a, b in zip(args, original, strict=True))
    del args
    target = ref.ref_program(*full)
    assert all(torch.equal(a, b) for a, b in zip(expected, target, strict=True))
    rule = ref.verification(*full)
    control, = rule.controls
    zero = control.run(ref.ref_program, full)
    assert not torch.count_nonzero(zero[0]) and torch.equal(zero[1], target[1])
    with unittest.TestCase().assertRaises(AssertionError):
        mod.check(zero, expected)
    for name in mod.variants(case):
        out = mod.build(case, name)(*original)
        mod.check(out, expected)
        rule.validator(out, target)
    print(case, seed, "matched", "inputs+ref", round(ref_seconds, 3), "all", round(perf_counter() - start, 3))


if __name__ == "__main__":
    import sys
    if len(sys.argv) == 3 and sys.argv[1] in kda_long.ALL_CASES:
        replay(sys.argv[1], int(sys.argv[2]))
    else:
        unittest.main()
