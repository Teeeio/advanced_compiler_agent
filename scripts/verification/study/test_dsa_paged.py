"""校验原布局、双种子、FP8 查表和 DSAPagedCall 的两个独立负例。"""
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import torch
import yaml

if __package__:
    from . import dsa_paged as dsa
else:
    import dsa_paged as dsa


ROOT = Path(__file__).resolve().parents[3]


class TestDSAPaged(unittest.TestCase):
    def test_manifest_and_ledger(self):
        ledger = ROOT / "scripts/verification/ledger/data/extra-team.json"
        cases = json.loads(ledger.read_bytes())[dsa.OP]["cases"]
        self.assertCountEqual(dsa.CASES, [r["name"] for r in cases])
        spec = ROOT / "TileOPs-ascend950/src/tileops/manifest/spec/attention.yaml"
        entry = yaml.safe_load(spec.read_text("utf-8"))[dsa.OP]
        self.assertCountEqual(dsa.CASES, [r["label"] for r in entry["workloads"]])
        for row in entry["workloads"]:
            cfg = dsa.CASES[row["label"]]
            lengths = cfg["lengths"]
            self.assertEqual(cfg["shape"], [row["NP"], row["PS"], 656])
            self.assertEqual(cfg["other_shape"], [len(lengths), row["S_q"], row["H"], 576])
            self.assertEqual((cfg["width"], cfg["topk"]), (row["W"], row["K"]))
            if len(set(lengths)) == 1:
                self.assertEqual(row["cache_lens"], f"repeat({lengths[0]}, {len(lengths)})")
            else:
                self.assertEqual(row["cache_lens"], "balanced_sizes(65544, 48)")
                self.assertEqual(lengths, [1366] * 24 + [1365] * 24)
            self.assertIsNone(row.get("sm_scale"))

    def test_all_256_codes(self):
        raw = torch.arange(255, -1, -1)
        decoded = dsa._table(torch.device("cpu")).index_select(0, raw.int())
        native = raw.byte().view(torch.float8_e4m3fn).float()
        self.assertTrue(torch.equal(decoded.view(torch.int32), native.view(torch.int32)))

    def test_physical_cache_controls_and_both_outputs(self):
        case = "ds-v32-mtp-128k"
        small = dict(shape=[8, 64, 656], other_shape=[2, 2, 4, 576],
                     lengths=[117, 256], width=4, topk=128)
        with patch.dict(dsa.CASES[case], small):
            first, _ = dsa.inputs(case, 75)
            args, expected = dsa.inputs(case, 193)
            q, kv, table, lengths, indices = args
            self.assertEqual([torch.equal(a, b) for a, b in zip(first, args)],
                             [False, False, True, True, True])
            self.assertEqual([a.dtype for a in args], [torch.bfloat16, torch.uint8] + [torch.int32] * 3)
            self.assertEqual(sorted(table.flatten().tolist()), list(range(8)))
            self.assertEqual((indices >= 0).sum(-1).tolist(), [[116, 117], [128, 128]])
            self.assertEqual([x.shape for x in expected], [(2, 2, 4, 512), (2, 2, 4)])
            self.assertEqual([x.dtype for x in expected], [torch.bfloat16, torch.float32])
            saved = [a.clone() for a in args]
            dropped, zeroed = indices.clone(), kv.clone()
            dropped[..., :64] = -1
            zeroed[..., 528:] = 0
            for name in dsa.variants(case):
                fn = dsa.build(case, name)
                dsa.check(fn(*args), expected)
                for cache, slots in ((kv, dropped), (zeroed, indices)):
                    with self.assertRaises(AssertionError):
                        dsa.check(fn(q, cache, table, lengths, slots), expected)
                dead = fn(q, kv, table, lengths, torch.full_like(indices, -1))
                self.assertFalse(torch.count_nonzero(dead[0]))
                self.assertTrue(torch.isneginf(dead[1]).all())
                self.assertTrue(all(torch.equal(a, b) for a, b in zip(saved, args)))
            for i in (0, 1):
                bad = [x.clone() for x in expected]
                bad[i].flatten()[0] += 1.
                with self.assertRaises(AssertionError):
                    dsa.check(bad, expected)


def replay(seed):
    """用原 1K 规格完整回放输入、参考、容差和负例。仅改 cache 私有流的种子。"""
    import inspect
    import sys
    tree = ROOT / "TileOPs-ascend950"
    sys.path[:0] = [str(tree / "src"), str(tree)]
    from tileops.manifest import load_adts, load_manifest
    from tileops.manifest.workload import entry_plan, instantiate
    from workloads.attention.dsa import DSAPagedCall

    case = "ds-v32-tp2-1k"
    entry = load_manifest()[dsa.OP]
    plan = entry_plan(dsa.OP, entry, load_adts(), resolve=False)
    row = next(row for row in entry["workloads"] if row["label"] == case)
    ref = DSAPagedCall(instantiate(plan, row, {}), device="cpu")
    args, expected = dsa.inputs(case, seed)
    with patch("workloads.workload_base.WORKLOAD_SEED", seed):
        original = ref.gen_inputs()
    assert all(torch.equal(x, y) for x, y in zip(args, original, strict=True))
    target = ref.ref_program(*original)
    rule = ref.verification(*original)
    bounds = inspect.getclosurevars(rule.validator).nonlocals
    for x, y, key in zip(expected, target, ("out_bound", "lse_bound"), strict=True):
        assert torch.equal(x, y) and torch.equal(x.dsa_bound, bounds[key])
    for control in rule.controls:
        with unittest.TestCase().assertRaises(AssertionError):
            dsa.check(control.run(ref.ref_program, original), expected)
    for name in dsa.variants(case):
        out = dsa.build(case, name)(*original)
        dsa.check(out, expected)
        rule.validator(out, target)
    print(case, seed, "matched inputs, outputs, bounds, controls and both variants")


if __name__ == "__main__":
    import sys
    if len(sys.argv) == 2 and sys.argv[1] == "replay":
        for seed in (1235, 75, 193):
            replay(seed)
    else:
        unittest.main()
