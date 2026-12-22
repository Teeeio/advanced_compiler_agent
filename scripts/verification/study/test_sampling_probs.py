"""Verify shape identities separately from new sampling input streams and statistics."""
import json
from pathlib import Path
import unittest

import numpy as np
import torch
import yaml

if __package__:
    from . import sampling_probs as study
else:
    import sampling_probs as study

ROOT = Path(__file__).resolve().parents[3]
TREE = ROOT / "TileOPs-ascend950"


class TestSamplingProbs(unittest.TestCase):
    def test_unique_shape_correspondence(self):
        spec = TREE / "src/tileops/manifest/spec/sampling.yaml"
        entry = yaml.safe_load(spec.read_text("utf8"))[study.OP]
        rows = entry["workloads"]
        ledger = ROOT / "scripts/verification/ledger/data/extra-team.json"
        cases = json.loads(ledger.read_bytes())[study.OP]["cases"]
        history = ROOT / "operators" / study.OP / "perf/per_case.json"
        saved = json.loads(history.read_bytes())["cases"]
        self.assertEqual(list(study.CASES), [c["name"] for c in cases])
        self.assertEqual(list(study.CASES), [c["case"] for c in saved])
        self.assertCountEqual([cfg["manifest_id"] for cfg in study.CASES.values()], [r["label"] for r in rows])
        self.assertEqual(entry["roofline"]["flops"], "B * V + B")
        signature = entry["signature"]
        self.assertEqual(signature["inputs"], {
            "probs": {"dtype": "float32", "shape": "[B, V]"},
            "seed": {"dtype": "int64", "shape": "[1]"},
            "offset": {"dtype": "int64", "shape": "[1]"},
        })
        self.assertEqual(signature["outputs"], {"samples": {"dtype": "int32", "shape": "[B]"}})
        for item in saved:
            label = item["case"]
            batch = int(label.rsplit("b", 1)[1])
            # 4 bytes per probability and output, plus the two int64 stream arguments.
            matches = [r for r in rows if r["B"] == batch and r["B"] * (r["V"] + 1) == item["flops"]
                       and 4 * r["B"] * (r["V"] + 1) + 16 == item["bytes"]]
            self.assertEqual(len(matches), 1, label)
            row, cfg = matches[0], study.CASES[label]
            self.assertEqual(cfg["manifest_id"], row["label"])
            self.assertEqual(cfg["shape"], [row["B"], row["V"]])
            self.assertEqual(cfg["dtype"], "float32")

    def test_distribution_and_negative_controls(self):
        args, ref = study.inputs("b1", 75)
        other, _ = study.inputs("b1", 193)
        self.assertFalse(torch.equal(args[0], other[0]))
        for variant in study.variants("b1"):
            fn = study.build("b1", variant)
            study.check(fn(*args), ref, args)
            study.probe(fn, args, device="cpu")

        def greedy(probs, seed, offset):
            return probs.argmax(1).int()

        study.check(greedy(*args), ref, args)
        with self.assertRaisesRegex(AssertionError, "six-sigma"):
            study.probe(greedy, args, device="cpu")
        for bad in (torch.tensor([-1], dtype=torch.int32), torch.tensor([args[0].size(1)], dtype=torch.int32),
                    ref.long(), ref[:, None]):
            with self.assertRaises(AssertionError):
                study.check(bad, ref, args)
        with self.assertRaisesRegex(AssertionError, "positive support"):
            study.check(torch.tensor([1], dtype=torch.int32), ref, (torch.tensor([[1., 0.]]), *args[1:]))

    def test_launch_shapes_and_trailing_zero_weights(self):
        # Same adversarial inputs as tests/ops/test_sampling.py.
        seed, offset = torch.tensor([1234]), torch.tensor([7])
        row = torch.rand(151936, generator=torch.Generator().manual_seed(3))
        row[::7] = 0
        row /= row.sum()
        cdf = row.double().cumsum(0)
        oracle = torch.searchsorted(cdf, cdf[-1] * study._cpu_draw(1234, 7, 0, 0), right=True)
        weights = np.random.default_rng(77).random((48, 256), dtype=np.float32)[-1]
        weights /= weights.sum()
        trailing = torch.zeros((1, 258 * 8192), dtype=torch.float32)
        trailing[0, :256 * 8192:8192] = torch.from_numpy(weights)
        for variant in study.variants("b1"):
            fn = study.build("b1", variant)
            for batch in (1, 17, 300):
                result = fn(row.expand(batch, -1).contiguous(), seed, offset)
                self.assertEqual(result[0], oracle)
            token = fn(trailing, torch.tensor([2160754]), offset)
            self.assertGreater(trailing[0, token.item()], 0)


def replay():
    """Direct CPU replay against the current manifest, including its independent distribution rule."""
    import sys

    sys.path[:0] = [str(TREE / "src"), str(TREE)]
    from tileops.manifest import load_adts, load_manifest
    from tileops.manifest.workload import entry_plan, instantiate
    from workloads.sampling import SamplingFromProbsWorkload

    entry = load_manifest()[study.OP]
    plan = entry_plan(study.OP, entry, load_adts(), resolve=False)
    rows = {r["label"]: r for r in entry["workloads"]}
    for case, cfg in study.CASES.items():
        call = instantiate(plan, rows[cfg["manifest_id"]], {})
        assert call.case_id == cfg["manifest_id"]
        workload = SamplingFromProbsWorkload(call, device="cpu")
        for seed in (75, 193):
            torch.random.default_generator.manual_seed(seed)
            args, expected = study.inputs(case, seed)
            assert all(torch.equal(x, y) for x, y in zip(args, workload.gen_inputs(), strict=True))
            actual = workload.ref_program(*args)
            assert torch.equal(actual, expected)
            rule = workload.verification(*args)
            for name in study.variants(case):
                fn = study.build(case, name)
                out = fn(*args)
                study.check(out, expected, args)
                study.probe(fn, args, device="cpu")
                rule.validator(out, actual)
                rule.probe(fn, args)
            print(case, call.case_id, seed, int(args[1]), int(args[2]), "passed", flush=True)
            del rule, args


if __name__ == "__main__":
    replay()
