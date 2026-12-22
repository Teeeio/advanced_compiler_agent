"""SSDChunkState 规格和 CPU 数值对照。TileLang 编译仍需实机验证。"""
from contextlib import nullcontext
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
import yaml

if __package__:
    from . import chunk_state_tile as study
else:
    import chunk_state_tile as study


class ChunkStateTileTest(unittest.TestCase):
    def test_manifest_and_ledger(self):
        root = Path(__file__).resolve().parents[3]
        spec = root / "TileOPs-ascend950/src/tileops/manifest/spec/mamba.yaml"
        ledger = root / "scripts/verification/ledger/data/extra-cases.json"
        data = yaml.safe_load(spec.read_text(encoding="utf-8"))[study.OP]["workloads"]
        rows = json.loads(ledger.read_text(encoding="utf-8"))[study.OP]["cases"]
        self.assertEqual(list(study.CASES), [r["name"] for r in rows])
        self.assertEqual(len(study.CASES), sum(len(r["dtype_cases"]) for r in data))
        for row in data:
            for dt in row["dtype_cases"]:
                case = f"{row['label']}-{dt['T']}-{dt['TD']}"
                cfg = study.CASES[case]
                self.assertEqual(cfg["shape"], [row["B"], row["NC"] * row["Q"], row["H"], row["P"]])
                self.assertEqual(cfg["dtype"], dt["T"])
                self.assertEqual(cfg["packed"], "seq_idx" in row.get("some", []))
                self.assertEqual((cfg["chunk_len"], cfg["state_size"]), (row["Q"], row["N"]))
                self.assertEqual((row["G"], dt["TD"]), (1, "float32"))

    def test_cpu_dsl(self):
        class GM:
            def __init__(self, value):
                self.value = value

            def __getitem__(self, index):
                return self.value[index:index + 256]

        def emulate(body):
            def run(dt, da):
                nonlocal lane
                out = torch.full_like(dt, torch.nan)
                for lane in range(len(dt) // 256):
                    body(GM(dt), GM(da), GM(out))
                return out
            return run

        def kernel(count, is_npu):
            self.assertTrue(is_npu)
            self.assertEqual(2 * count, args[2].numel() // 256)
            return nullcontext(divmod(lane, 2))

        lane = 0
        language = SimpleNamespace(
            prim_func=emulate, Tensor=lambda shape, kind: (shape, kind), Kernel=kernel,
            Scope=lambda _: nullcontext(), copy=lambda src, dst: dst.copy_(src), barrier_all=lambda: None,
            alloc_ub=lambda shape, kind: torch.empty(shape, dtype=getattr(torch, kind)),
            tile=SimpleNamespace(mul=lambda dst, a, b: torch.mul(a, b, out=dst),
                                 add=lambda dst, a, b: torch.add(a, b, out=dst),
                                 sub=lambda dst, a, b: torch.sub(a, b, out=dst),
                                 max=lambda dst, a, b: torch.maximum(a, b, out=dst),
                                 exp=lambda dst, a: torch.exp(a, out=dst)),
        )
        tl = SimpleNamespace(jit=lambda out_idx: lambda factory: factory, language=language)
        with patch.dict(sys.modules, {"tilelang": tl, "tilelang.language": language}):
            for case, cfg in study.CASES.items():
                # 两块完整 Q 轴和原始通道。保留多个批次、多个头以检查布局。
                with patch.dict(cfg, shape=[2, 512, 8, 64]):
                    for seed in (75, 193):
                        args, ref = study.inputs(case, seed)
                        saved = [t.clone() for t in args]
                        for variant in study.variants(case):
                            with self.subTest(case=case, seed=seed, variant=variant):
                                run = study.build(case, variant)
                                study.check(run(*args), ref)
                                self.assertTrue(all(torch.equal(a, b) for a, b in zip(args, saved)))
                                if cfg["packed"]:
                                    # 原样例在块间切分。另测块内跨序列、负末标号、非单调衰减。
                                    x, mat, dt, da, ids = args
                                    ids = ids.clone()
                                    ids[:, 255] = 1
                                    ids[:, -1] = -1
                                    y = run(x, mat, dt, da.flip(-1), ids)
                                    only_end = (dt[:, :, 0, -1, None, None] * mat[:, 255, :, None].float()
                                                * x[:, 255, :, :, None].float())
                                    torch.testing.assert_close(y[:, 0], only_end, rtol=1e-5, atol=1e-5)
                                    self.assertEqual(torch.count_nonzero(y[:, 1]), 0)

    def test_fp32_threshold(self):
        x = torch.zeros(1, 1, 1, 1, 1)
        with self.assertRaises(AssertionError):
            study.check(x + 2e-5, x)


if __name__ == "__main__":
    unittest.main()
