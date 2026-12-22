"""Engram 历史交付规格、两种子、全输出和边界测试。"""
import json
from pathlib import Path
import unittest

import torch
import yaml

if __package__:
    from . import engram_bwd, engram_decode
else:
    import engram_bwd
    import engram_decode


ROOT = Path(__file__).resolve().parents[3]


class EngramStudyTest(unittest.TestCase):
    def test_historical_ids(self):
        data = ROOT / "scripts/verification/ledger/data/base.json"
        ledger = json.loads(data.read_text(encoding="utf-8"))["byOp"]
        spec = ROOT / "tilelang-mlir-ascend-950/examples/TileOPs/tileops/manifest/sequence_modeling.yaml"
        manifest = yaml.safe_load(spec.read_text(encoding="utf-8"))
        for module in (engram_bwd, engram_decode):
            perf = ROOT / "operators" / module.OP / "perf"
            rows = json.loads((perf / "perf.json").read_text(encoding="utf-8"))["cases"]
            ids = [c["name"] for c in ledger[module.OP]["cases"]]
            if module is engram_bwd:
                # 反向优化日志三条实测值落在历史第二组；首组前向和尾组解码均排除。
                times = [8.519, 7.508, 13.195]
                self.assertEqual([r["t_op_us"] for r in rows[3:6]], times)
                log = (perf / "opt_log.md").read_text(encoding="utf-8")
                for t in times:
                    self.assertIn(str(t), log)
                ids, rows = ids[3:6], rows[3:6]
            self.assertEqual(list(module.CASES), ids)
            for name, row in zip(ids, rows, strict=True):
                cfg, params = module.CASES[name], row["params"]
                self.assertEqual((cfg["dtype"], cfg["eps"]), (params["dtype"], params["eps"]))
                if module is engram_bwd:
                    self.assertEqual(cfg["shape"], [params[k] for k in ("M", "seq_len", "d")])
                    self.assertEqual(name, row["label"] + "-" + cfg["dtype"] + " #2")
                else:
                    entry = next(w for w in manifest[module.OP]["workloads"] if w["label"] == row["label"])
                    self.assertEqual(cfg["shape"], entry["e_t_shape"])
                    self.assertEqual(entry["conv_state_shape"], [cfg["shape"][0], cfg["conv_len"], cfg["d"]])
                    for key in ("d", "conv_len", "max_conv_len", "dilation"):
                        self.assertEqual(cfg[key], params[key])
                    self.assertEqual(params["conv_kernel_size"], 4)

    def test_full_shapes_all_outputs(self):
        for module in (engram_bwd, engram_decode):
            for case in module.CASES:
                for seed in (75, 193):
                    args, expected = module.inputs(case, seed)
                    saved = [x.clone() for x in args]
                    for variant in module.variants(case):
                        with self.subTest(case=case, seed=seed, variant=variant):
                            run = module.build(case, variant)
                            got = run(*args)
                            module.check(got, expected)
                            self.assertTrue(all(torch.equal(x, y) for x, y in zip(args, saved)))
                            if module is engram_bwd:
                                self.assertEqual([x.dtype for x in got], [args[0].dtype] * 3 + [torch.float32] * 3)
                                self.assertTrue(all(torch.count_nonzero(x) == 0
                                                    for x in run(torch.zeros_like(args[0]), *args[1:])))
                            else:
                                self.assertEqual(len(got), 2)
                                self.assertEqual(got[1].shape[1], module.CASES[case]["max_conv_len"])
                            for i in range(len(got)):
                                wrong = (*got[:i], got[i] + 1.0, *got[i + 1:])
                                with self.assertRaises(AssertionError):
                                    module.check(wrong, expected)

    def test_partial_cache_and_dilation(self):
        case = "decode-partial-cache-float16"
        args, _ = engram_decode.inputs(case, 75)
        embed, hidden, state, wk, wv, wh, wg, taps = args
        # 左补 7 行后，历史位置 3、6 都是零，位置 9 是原第 2 行。
        state.copy_(torch.arange(1, 6)[None, :, None])
        taps.fill_(1)
        for variant in engram_decode.variants(case):
            y, cache = engram_decode.build(case, variant)(torch.zeros_like(embed), hidden, state,
                                                         wk, wv, wh, wg, taps)
            self.assertEqual(cache.shape, (2, 12, 256))
            self.assertTrue(torch.equal(cache[:, 6:11], state))
            self.assertEqual(torch.count_nonzero(cache[:, :6]), 0)
            self.assertEqual(torch.count_nonzero(cache[:, -1]), 0)
            self.assertTrue(torch.equal(y, torch.nn.functional.silu(state[:, 2].float()).half()))

    def test_backward_causality(self):
        case = "train-s64-float16 #2"
        args, _ = engram_bwd.inputs(case, 75)
        dy = torch.zeros_like(args[0])
        dy[0, 0] = args[0][0, 0]
        for variant in engram_bwd.variants(case):
            grad = engram_bwd.build(case, variant)(dy, *args[1:])
            for g in grad[:3]:
                self.assertEqual(torch.count_nonzero(g[:, 1:]), 0)
                self.assertEqual(torch.count_nonzero(g[1]), 0)
            self.assertEqual(torch.count_nonzero(grad[-1][:3]), 0)
            self.assertGreater(torch.count_nonzero(grad[-1][3]), 0)


if __name__ == "__main__":
    unittest.main()
