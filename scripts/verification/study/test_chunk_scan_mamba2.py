"""验证单组清单、块边界、可选参数、原始容差和 Mamba2 独立逐步递推。"""
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import torch
import yaml

if __package__:
    from . import chunk_scan, mamba2
else:
    import chunk_scan
    import mamba2


class ScanMamba2Test(unittest.TestCase):
    def test_manifest_and_ledger(self):
        root = Path(__file__).resolve().parents[3]
        spec = root / "TileOPs-ascend950/src/tileops/manifest/spec/mamba.yaml"
        data = yaml.safe_load(spec.read_text(encoding="utf-8"))
        ledger = root / "scripts/verification/ledger/data"
        scan = json.loads((ledger / "extra-team.json").read_text(encoding="utf-8"))
        full = json.loads((ledger / "base.json").read_text(encoding="utf-8"))["byOp"]
        for module, src in ((chunk_scan, scan), (mamba2, full)):
            self.assertEqual(list(module.CASES), [row["name"] for row in src[module.OP]["cases"]])
            workload = data[module.OP]["workloads"]
            self.assertEqual(len(module.CASES), sum(len(row["dtype_cases"]) for row in workload))
            for row in workload:
                self.assertEqual(row["G"], 1)
                for dtype in row["dtype_cases"]:
                    kind = dtype["T"]
                    if module is chunk_scan:
                        suffix = "fp16" if kind == "float16" else "bf16"
                        cfg = module.CASES[row["label"].removeprefix("mamba2-") + "-" + suffix]
                        shape = [row["B"], row["NC"] * row["Q"], row["H"], row["P"]]
                        self.assertEqual(cfg["chunk_len"], row["Q"])
                    else:
                        cfg = module.CASES[row["label"] + "-" + kind]
                        shape = [row[k] for k in ("Bsz", "S", "H", "P")]
                        self.assertEqual(cfg["bias"], "dt_bias" in row.get("some", []))
                        self.assertEqual(cfg["initial"], "initial_states" in row.get("some", []))
                        params = data[module.OP]["signature"]["params"]
                        self.assertTrue(params["dt_softplus"]["default"])
                        self.assertEqual(cfg["chunk_len"], params["chunk_size"]["default"])
                    self.assertEqual((cfg["dtype"], cfg["shape"], cfg["state_size"]), (kind, shape, row["N"]))

    def test_double_seed(self):
        for module in (chunk_scan, mamba2):
            for case, cfg in module.CASES.items():
                # 缩减头数、通道和状态维，保留完整 Q=256，并跨 4/16 块边界。
                with patch.dict(cfg, shape=[2, 9 * 256, 4, 8], state_size=16):
                    for seed in (75, 193):
                        args, ref = module.inputs(case, seed)
                        before = [x.clone() for x in args]
                        for variant in module.variants(case):
                            with self.subTest(case=case, seed=seed, variant=variant):
                                out = module.build(case, variant)(*args)
                                module.check(out, ref)
                                self.assertTrue(all(torch.equal(x, y) for x, y in zip(args, before)))
                    if module is chunk_scan:
                        tol = 1e-3 if cfg["dtype"] == "float16" else 2e-3
                        self.assertEqual(ref.scan_atol, tol)
                        with self.assertRaises(AssertionError):
                            module.check(ref + 1.1 * tol, ref)
                    else:
                        self.assertEqual(len(args), 5 + cfg["bias"] + cfg["initial"])
                        tol = 1e-2 if cfg["dtype"] == "float16" else 2e-2
                        self.assertEqual(ref[0].mamba_atol, tol)
                        with self.assertRaises(AssertionError):
                            module.check((ref[0], ref[1] + 1.1 * tol), ref)

    def test_mamba_against_one_step_recurrence(self):
        case = "mamba2-1p3b-dt-bias-init-float16"
        with patch.dict(mamba2.CASES[case], shape=[1, 512, 2, 4], state_size=8):
            (x, dt, a, mat, proj, bias, state), ref = mamba2.inputs(case, 75)
            steps = torch.nn.functional.softplus(dt + bias)
            seq = []
            for i in range(512):
                step = steps[:, i, :, None, None]
                state = ((step * a[:, None, None]).exp() * state
                         + step * x[:, i, :, :, None].float() * mat[:, i, :, None, :].float())
                seq.append((state * proj[:, i, :, None, :].float()).sum(-1))
            torch.testing.assert_close(ref[0], torch.stack(seq, dim=1), atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(ref[1], state, atol=1e-5, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
