"""GLA 分块对照。包含状态传递、未初始化与已初始化用例以及两项余弦门槛。"""
import json
from pathlib import Path
import unittest

import torch
import yaml

if __package__:
    from . import gla_chunk as study
else:
    import gla_chunk as study


class GLAChunkTest(unittest.TestCase):
    def test_ledger_and_manifest(self):
        root = Path(__file__).resolve().parents[3]
        ledger = root / "scripts/verification/ledger/data/extra-team.json"
        perf = root / "operators" / study.OP / "perf/per_case.json"
        spec = root / "TileOPs-ascend950/src/tileops/manifest/spec/linear_attention.yaml"
        rows = json.loads(ledger.read_text(encoding="utf-8"))[study.OP]["cases"]
        self.assertEqual(list(study.CASES), [r["name"] for r in rows])
        self.assertEqual(list(study.CASES), [r["case"] for r in json.loads(perf.read_text(encoding="utf-8"))["cases"]])
        specs = yaml.safe_load(spec.read_text(encoding="utf-8"))[study.OP]["workloads"]
        self.assertEqual(len(study.CASES), sum(len(r["dtype_cases"]) for r in specs))
        for row in specs:
            for kind in row["dtype_cases"]:
                suffix = "fp16" if kind["T"] == "float16" else "bf16"
                cfg = study.CASES[row["label"].removeprefix("train-") + "-" + suffix]
                self.assertEqual(cfg["shape"], [row[k] for k in ("B", "S", "H", "DK")])
                self.assertEqual(row["DK"], row["DV"])
                self.assertEqual(cfg["initial"], "initial_state" in row.get("some", []))
                self.assertEqual(cfg["dtype"], kind["T"])
                self.assertEqual(cfg["chunk_size"], row["chunk_size"])
                self.assertEqual(cfg["scale"], row["scale"])
                count = row["S"] // row["chunk_size"]
                self.assertEqual(count & (count - 1), 0)

    def test_both_seeds(self):
        for case, cfg in study.CASES.items():
            for seed in (75, 193):
                args, ref = study.inputs(case, seed)
                self.assertEqual(len(args), 4 + cfg["initial"])
                saved = [t.clone() for t in args]
                for variant in study.variants(case):
                    with self.subTest(case=case, seed=seed, variant=variant):
                        out = study.build(case, variant)(*args)
                        self.assertEqual(out[1].dtype, torch.float32)
                        study.check(out, ref)
                        self.assertTrue(all(torch.equal(x, y) for x, y in zip(args, saved)))

    def test_prefix_carries_with_zero_decay(self):
        # 实际随机对数门控在块间衰减很强。用 g=0 强制所有前缀的贡献完整保留。
        case = "4k-fp16"
        shape = study.CASES[case]["shape"]
        query = torch.zeros(shape, dtype=torch.float16)
        query[..., 0] = 1
        initial = torch.zeros(2, 4, 64, 64)
        initial[..., 0, 0] = 64
        for variant in study.variants(case):
            y, state = study.build(case, variant)(query, query, query, torch.zeros_like(query), initial)
            wanted = (torch.arange(1, shape[1] + 1) + 64).float().mul(0.125).half()
            self.assertTrue(torch.equal(y[..., 0], wanted[None, :, None].expand_as(y[..., 0])))
            self.assertTrue((state[..., 0, 0] == 64 + shape[1]).all())
            self.assertEqual(torch.count_nonzero(state), 8)

    def test_alignment_required_for_both_outputs(self):
        y = torch.full((32,), 1e-3, dtype=torch.float16)
        state = torch.full((32,), 1e-3, dtype=torch.float32)
        for bad in ((-y, state), (y, -state), (y, torch.zeros_like(state))):
            with self.assertRaises(AssertionError):
                study.check(bad, (y, state))


if __name__ == "__main__":
    unittest.main()
