"""Cross-check the archived performance cases, cache semantics and dual gates."""
import json
from pathlib import Path
import unittest

import torch

if __package__:
    from . import rope_history as study
else:
    import rope_history as study


class TestHistoricalRoPE(unittest.TestCase):
    def test_production_cases(self):
        root = Path(__file__).resolve().parents[3]
        perf = root / "operators/RoPEFwdOp/perf/perf.json"
        ledger = root / "scripts/verification/ledger/data/base.json"
        names = [x["name"] for x in json.loads(ledger.read_text("utf8"))["byOp"][study.OP]["cases"]]
        self.assertEqual(list(study.CASES), names)
        rows = json.loads(perf.read_text("utf8"))["cases"]
        self.assertEqual(len(rows), 7)
        for row, (key, cfg) in zip(rows, study.CASES.items(), strict=True):
            params = row["params"]
            self.assertEqual(key, f"{row['label']}-{params['dtype']}")
            self.assertEqual(cfg["shape"], params["query_shape"])
            self.assertEqual(cfg["other_shape"], params["key_shape"] or [])
            self.assertEqual(cfg["shape"][:-1], params["positions_shape"])
            for p in ("head_size", "rotary_dim", "is_neox_style", "max_position_embeddings",
                      "base", "dtype", "position_dtype"):
                self.assertEqual(cfg[p], params[p])

    def test_both_seeds_reuse_cache(self):
        for case in ("llama3-8b-decode-b64-bfloat16", "gptj-6b-decode-b32-float16",
                     "phi-2-query-only-bfloat16"):
            cfg = study.CASES[case]
            kernels = [study.build(case, variant) for variant in study.variants(case)]
            for seed in (75, 193):
                args, expected = study.inputs(case, seed)
                self.assertEqual(len(expected), len(args) - 1)
                for fn in kernels:
                    actual = fn(*args)
                    study.check(actual, expected)
                    for x, y in zip(args[1:], actual, strict=True):
                        tail = slice(cfg["rotary_dim"], None)
                        self.assertTrue(torch.equal(x.view(-1, cfg["head_size"])[:, tail],
                                                    y.view(-1, cfg["head_size"])[:, tail]))

    def test_position_not_row_number(self):
        name = "llama3-8b-decode-b64-bfloat16"
        (pos, q, k), _ = study.inputs(name, 75)
        pos.zero_()
        for variant in study.variants(name):
            study.check(study.build(name, variant)(pos, q, k), (q, k))

    def test_precision_and_missing_key(self):
        ref = torch.ones(16, dtype=torch.bfloat16)
        with self.assertRaisesRegex(AssertionError, "max_abs_err"):
            study.check((ref + 1 / 128,), (ref,))
        with self.assertRaises(ValueError):
            study.check((ref,), (ref, ref))


if __name__ == "__main__":
    unittest.main()
