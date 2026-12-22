"""CPU checks of dense GQA, including the source mask convention and partial RoPE."""
import json
from pathlib import Path
import unittest

import torch
import yaml

if __package__:
    from . import gqa_dense as study
else:
    import gqa_dense as study


class TestDenseGQA(unittest.TestCase):
    def test_manifest(self):
        root = Path(__file__).resolve().parents[3]
        data = root / "scripts/verification/ledger/data/base.json"
        ledger = json.loads(data.read_text("utf8"))["byOp"][study.OP]["cases"]
        excluded = "prefill-scaled-float8_e4m3fn"
        self.assertEqual(len(study.CASES), 28)
        self.assertEqual(list(study.CASES), [c["name"] for c in ledger if c["name"] != excluded])
        path = root / "TileOPs-ascend950/src/tileops/manifest/spec/attention.yaml"
        rows = yaml.safe_load(path.read_text("utf8"))[study.OP]["workloads"]
        for row in rows:
            self.assertTrue(row.get("is_causal", True))
            for dtype in row["dtype_cases"]:
                name = f"{row['label']}-{dtype['T']}"
                if name == excluded:
                    continue
                cfg = study.CASES[name]
                self.assertEqual(cfg["shape"], [row["B"], row["S_q"], row["H"], row["D"]])
                self.assertEqual(cfg["other_shape"], [row["B"], row["S_kv"], row["H_kv"], row["D"]])
                self.assertEqual(cfg["dtype"], dtype["T"])
                self.assertEqual(cfg["softcap"], row.get("softcap", 0))
                self.assertEqual(cfg["rotary"], row.get("rotary_dim", 0))

    def test_full_cases(self):
        for name in ("qwen3-30b-1k-float16", "prefill-rope-float16", "prefill-rope-bfloat16",
                     "qwen3-8b-chunked-prefill-bfloat16"):
            for seed in (75, 193):
                args, ref = study.inputs(name, seed)
                for variant in study.variants(name):
                    with self.subTest(name=name, seed=seed, variant=variant):
                        study.check(study.build(name, variant)(*args), ref)

    def test_neox_positions(self):
        x = torch.arange(12, dtype=torch.float16).view(1, 2, 1, 6)
        cos = torch.tensor([[1, 1], [0, 0], [-1, -1]])
        sin = torch.tensor([[0, 0], [1, 1], [0, 0]])
        expected = torch.tensor([[-2, -3, 0, 1, 4, 5], [-6, -7, -8, -9, 10, 11]])
        self.assertTrue(torch.equal(study._neox(x, cos, sin).view(2, 6), expected))

    def test_bottom_right_and_softcap(self):
        # Synthetic negative control only. Full manifest measurements use the shapes above.
        cfg = dict(shape=[1, 2, 2, 1], other_shape=[1, 3, 1, 1], rotary=0, softcap=50.)
        q = torch.full((1, 2, 2, 1), 100., dtype=torch.float16)
        k = torch.tensor([1, 2, 3], dtype=q.dtype).reshape(1, 3, 1, 1)
        v = torch.tensor([0, 1, 100], dtype=q.dtype).reshape_as(k)
        scores = 50 * (k.float().flatten() * 2).tanh()
        ref = torch.stack([scores[:n].softmax(0) @ v.float().flatten()[:n] for n in (2, 3)])
        ref = ref.to(q.dtype).view(1, 2, 1, 1).expand_as(q)
        for variant in study.variants(None):
            study.check(study.make_kernel(cfg, variant, False)(q, k, v), ref)


if __name__ == "__main__":
    unittest.main()
