import json
from pathlib import Path
import unittest

import torch
import yaml

if __package__:
    from . import mha_decode as study
else:
    import mha_decode as study


class TestPagedDecode(unittest.TestCase):
    def test_contract(self):
        root = Path(__file__).resolve().parents[3]
        path = root / "TileOPs-ascend950/src/tileops/manifest/spec/attention.yaml"
        rows = yaml.safe_load(path.read_text("utf8"))[study.OP]["workloads"]
        data = root / "scripts/verification/ledger/data/extra-team.json"
        ledger = json.loads(data.read_text("utf8"))[study.OP]["cases"]
        self.assertEqual(list(study.CASES), [c["name"] for c in ledger])
        self.assertEqual(len(study.CASES), 7)
        for row in rows:
            cfg = study.CASES[row["label"] + "-fp16"]
            batch, sq, h, d = cfg["other_shape"]
            self.assertEqual([sq, h, d], [row["S_q"], row["H"], row["D"]])
            self.assertEqual(cfg["shape"], [row["N_kv"], h, d])
            self.assertEqual(cfg["page"], row["page_size"])
            self.assertEqual(cfg["width"], row["W"])
            self.assertEqual(cfg["causal"], row.get("is_causal", False))
            self.assertEqual(row["dtype_cases"], [{"T": cfg["dtype"]}])
            self.assertEqual(row["kv_lens"], [cfg["length"]] if batch == 1 else f"repeat({cfg['length']}, {batch})")

    def test_six_small_cases(self):
        for case in study.CASES:
            if case == "opt-1.3b-b16-fp16":
                continue
            for seed in (75, 193):
                args, expected = study.inputs(case, seed)
                for variant in study.variants(case):
                    with self.subTest(case=case, seed=seed, variant=variant):
                        study.check(study.build(case, variant)(*args), expected)

    def test_shared_pages_and_partial_causal_tail(self):
        case = "speculative-decode-fp16"
        (q, k, v, lengths, table), _ = study.inputs(case, 75)
        # Uniform scores make each output the mean of the visible prefix.
        q.zero_()
        k.zero_()
        lengths[0] = 998
        values = torch.arange(len(v), dtype=torch.float16)
        v[:] = values[:, None, None]
        expected = torch.empty_like(q)
        for b in range(2):
            logical = values.view(4, 256)[table[b].long()].flatten().float()
            for row in range(4):
                expected[b, row].fill_(logical[:lengths[b].item() - 3 + row].mean())
        for variant in study.variants(case):
            study.check(study.build(case, variant)(q, k, v, lengths, table), expected)

    def test_cosine_rejects_small_sign_error(self):
        ref = torch.full((1, 1, 8, 64), 2e-4, dtype=torch.float16)
        with self.assertRaisesRegex(AssertionError, "cosine"):
            study.check(-ref, ref)


if __name__ == "__main__":
    unittest.main()
