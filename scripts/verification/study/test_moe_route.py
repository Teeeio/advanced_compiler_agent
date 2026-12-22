"""核对路由索引、填充、逆映射和独立复验输入。"""
import json
import unittest
from pathlib import Path

import torch
import yaml

if __package__:
    from . import moe_align, moe_pre
else:
    import moe_align, moe_pre


class MoERouteTest(unittest.TestCase):
    def test_original_cases(self):
        root = Path(__file__).resolve().parents[3]
        spec = root / "TileOPs-ascend950/src/tileops/manifest/spec/moe.yaml"
        data = yaml.safe_load(spec.read_text(encoding="utf-8"))
        ledger = root / "scripts/verification/ledger/data"
        base = json.loads((ledger / "base.json").read_text(encoding="utf-8"))["byOp"]
        extra = json.loads((ledger / "extra-team.json").read_text(encoding="utf-8"))
        for mod in (moe_pre, moe_align):
            cases = (base | extra)[mod.OP]["cases"]
            self.assertEqual(list(mod.CASES), [r["name"] for r in cases])
        for row in data[moe_pre.OP]["workloads"]:
            self.assertEqual(row["layout"]["contiguous"],
                             dict(packing="tight", metadata_kind="physical_psum", alignment=1))
            for dtype in row["dtype_cases"]:
                name = row["label"] + "-" + dtype["D"]
                self.assertEqual(moe_pre.CASES[name], dict(shape=[row["T"], row["H"]], k=row["K"],
                                 experts=row["num_local_experts"], dtype=dtype["D"], backend="torch"))
        for row in data[moe_align.OP]["workloads"]:
            self.assertEqual(moe_align.CASES[row["label"] + "-int32"],
                             dict(shape=[row["T"], row["K"]], block=row["block_size"],
                                  experts=row["num_experts"], dtype="int32", backend="torch"))

    def test_dual_seed(self):
        for mod in (moe_pre, moe_align):
            for case, cfg in mod.CASES.items():
                for seed in (75, 193):
                    with self.subTest(case=case, seed=seed):
                        args, ref = mod.inputs(case, seed)
                        if seed == 75:
                            original = args[0].clone()
                        else:
                            self.assertFalse(torch.equal(args[0], original))
                        saved = tuple(x.clone() for x in args)
                        ids = args[-1]
                        self.assertTrue(((0 <= ids) & (ids < cfg["experts"])).all())
                        self.assertTrue((ids.sort(1).values.diff(dim=1) > 0).all())
                        for variant in mod.variants(case):
                            got = mod.build(case, variant)(*args)
                            mod.check(got, ref)
                            self.assertTrue(all(torch.equal(x, y) for x, y in zip(args, saved)))
                        if mod is moe_pre:
                            rows, ends, inverse = ref
                            self.assertTrue(torch.equal(rows[inverse.long()], args[0].repeat_interleave(cfg["k"], 0)))
                            self.assertTrue(torch.equal(torch.searchsorted(ends, inverse, right=True), ids.flatten()))
                        else:
                            routes, owners, count = ref
                            real = routes < ids.numel()
                            self.assertEqual(real.sum(), ids.numel())
                            self.assertTrue(torch.equal(owners.repeat_interleave(cfg["block"])[:len(routes)][real],
                                                        ids.flatten()[routes[real].long()]))
                            self.assertTrue((owners[count.item() // cfg["block"]:] == cfg["experts"]).all())
                        with self.assertRaises(AssertionError):
                            mod.check((ref[0], ref[1], ref[2] + 1), ref)
