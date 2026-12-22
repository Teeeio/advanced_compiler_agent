"""验证链式采样的历史 ID、固定随机流、支持集和独立统计检查。"""
import hashlib
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import torch
import yaml

if __package__:
    from . import sampling_chain as study
else:
    import sampling_chain as study


ROOT = Path(__file__).resolve().parents[3]


class TestChain(unittest.TestCase):
    def test_historical_workloads(self):
        spec = ROOT / "TileOPs-ascend950/src/tileops/manifest/spec/sampling.yaml"
        original = yaml.safe_load(spec.read_text("utf-8"))[study.OP]
        perf = ROOT / "operators" / study.OP / "perf/perf.json"
        history = json.loads(perf.read_bytes())["cases"]
        ledger = ROOT / "scripts/verification/ledger/data/base.json"
        cases = json.loads(ledger.read_bytes())["byOp"][study.OP]["cases"]
        self.assertEqual(list(study.CASES), [r["name"] for r in cases])
        self.assertEqual(len(history), len(study.CASES))
        dtype = original["signature"]["inputs"]["draft_probs"]["dtype"]
        # tests/benchmark/bench_chain_speculative_sampling.py::_bench_params 的命名。
        self.assertEqual(dtype, "float32")
        for spec, saved in zip(original["workloads"], history, strict=True):
            self.assertEqual(saved["label"], f"{spec['label']}-{dtype}")
            b, n, v = spec["B"], spec["N"], spec["V"]
            self.assertEqual(saved["params"], {"batch": b, "num_draft": n, "vocab": v})
            cfg = study.CASES[saved["label"]]
            self.assertEqual(cfg["shape"], [b, n, v])
            self.assertEqual(cfg["other_shape"], [b, n + 1, v])

    def test_statistical_probe_and_seeds(self):
        case = "llama-8b-b16-n4-float32"
        with patch.dict(study.CASES[case], shape=[16, 4, 64]):
            first, _ = study.inputs(case, 75)
            second, expected = study.inputs(case, 193)
            self.assertFalse(torch.equal(first[0], second[0]))
            self.assertFalse(torch.equal(first[2], second[2]))
            self.assertTrue(torch.equal(first[1], second[1]))
            for name in study.variants(case):
                fn = study.build(case, name)
                out = fn(*second)
                study.check(out, expected, second)
                study.probe(fn, second, device="cpu")

            # 选择残差最大项可满足结构约束，但必须被独立试验拒绝。
            def greedy(draft, ids, target, key, offset):
                tokens, stop = fn(draft, ids, target, key, offset)
                rows = torch.arange(len(ids))
                padded = torch.cat((draft, torch.zeros_like(draft[:, :1])), 1)
                weight = (target[rows, stop] - padded[rows, stop]).clamp_min(0)
                tokens[rows, stop] = weight.argmax(1).int()
                return tokens, stop

            study.check(greedy(*second), expected, second)
            with self.assertRaisesRegex(AssertionError, "six-sigma"):
                study.probe(greedy, second, device="cpu")

    def test_rejection_and_bonus(self):
        draft = torch.tensor([[[1., 0.]], [[1., 0.]]])
        ids = torch.zeros((2, 1), dtype=torch.int32)
        target = torch.tensor([[[0., 1.], [1., 0.]], [[1., 0.], [0., 1.]]])
        args = draft, ids, target, torch.tensor([4]), torch.tensor([1])
        valid = torch.tensor([[1, -1], [0, 1]], dtype=torch.int32), torch.tensor([0, 1], dtype=torch.int32)
        for name in study.variants(None):
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(study.build(None, name)(*args), valid)))
        for bad in ([[0, -1], [0, 1]], [[1, 0], [0, 1]], [[1, -1], [1, 1]], [[1, -1], [0, 0]]):
            with self.assertRaises(AssertionError):
                study.check((torch.tensor(bad, dtype=torch.int32), valid[1]), valid, args)
        with self.assertRaises(AssertionError):
            study.check((valid[0], valid[1].flip(0)), valid, args)


def replay():
    """直接执行本文件时逐项调用官方 CPU 参考和原始检查，并展示两个输入流的指纹。"""
    import sys
    tree = ROOT / "TileOPs-ascend950"
    sys.path[:0] = [str(tree / "src"), str(tree)]
    from tileops.manifest import load_adts, load_manifest
    from tileops.manifest.workload import instantiate, entry_plan
    from workloads.sampling import ChainSpeculativeSamplingWorkload

    entry = load_manifest()[study.OP]
    plan = entry_plan(study.OP, entry, load_adts(), resolve=False)
    for row in entry["workloads"]:
        case = row["label"] + "-float32"
        ref = ChainSpeculativeSamplingWorkload(instantiate(plan, row, {}), device="cpu")
        hashes = []
        for seed in (75, 193):
            torch.random.default_generator.manual_seed(seed)
            args, expected = study.inputs(case, seed)
            assert all(torch.equal(x, y) for x, y in zip(args, ref.gen_inputs(), strict=True))
            actual = ref.ref_program(*args)
            assert all(torch.equal(x, y) for x, y in zip(actual, expected, strict=True))
            hashes.append([hashlib.sha256(memoryview(x.numpy())).hexdigest()[:12] for x in (args[0], args[2])])
            print(case, seed, int(args[-2]), int(args[-1]), *hashes[-1], flush=True)
            rule = ref.verification(*args)
            for name in study.variants(case):
                fn = study.build(case, name)
                out = fn(*args)
                study.check(out, expected, args)
                study.probe(fn, args, device="cpu")
                rule.validator(out, actual)
                rule.probe(fn, args)
            del rule, args
        assert all(a != b for a, b in zip(*hashes))


if __name__ == "__main__":
    replay()
