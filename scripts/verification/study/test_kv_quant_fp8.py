"""Match the 950 delivery IDs, retain FP8 storage and check negative controls."""
import json
from pathlib import Path
import unittest

import torch
import yaml

if __package__:
    from . import kv_gather_fp8 as gather, kv_mla_fp8 as mla, kv_write_fp8 as write, quant_fp8 as quant
else:
    import kv_gather_fp8 as gather
    import kv_mla_fp8 as mla
    import kv_write_fp8 as write
    import quant_fp8 as quant


class FP8CacheTest(unittest.TestCase):
    def test_delivery_ids_and_shapes(self):
        root = Path(__file__).resolve().parents[3]
        manifests = root / "TileOPs-ascend950/src/tileops/manifest/spec"
        attention = yaml.safe_load((manifests / "attention.yaml").read_text("utf8"))
        q = yaml.safe_load((manifests / "quantization.yaml").read_text("utf8"))
        data = root / "scripts/verification/ledger/data"
        ledger = json.loads((data / "base.json").read_text("utf8"))["byOp"]
        ledger.update(json.loads((data / "extra-team.json").read_text("utf8")))
        for module in (gather, write, mla, quant):
            ids = [r["name"] for r in ledger[module.OP]["cases"] if module is quant or "fp8" in r["name"]]
            self.assertEqual(list(module.CASES), ids)
            if module is quant:
                entry = q["FP8QuantFwdOp"]
                self.assertEqual(quant.MANIFEST_OP, "FP8QuantFwdOp")
                self.assertEqual(list(entry["signature"]["outputs"]), ["scale_tensor", "output_tensor"])
                perf = root / "operators" / quant.OP / "perf/perf_records.jsonl"
                records = [json.loads(line)["workload_id"] for line in perf.read_text("utf8").splitlines()]
                self.assertEqual(set(ids), set(records))
            else:
                entry = attention[module.OP]
            rows = [(r, d) for r in entry["workloads"] for d in r["dtype_cases"]
                    if module is quant or d["KV"] == "float8_e4m3fn"]
            for (r, d), (name, cfg) in zip(rows, module.CASES.items(), strict=True):
                label = r["label"] if module is gather else "-".join((r["label"], *d.values()))
                self.assertEqual(name, label)
                if module is gather:
                    self.assertEqual(cfg["shape"], [r["NP"], r["PS"], *r["E"]])
                    self.assertEqual(cfg["other_shape"], [r["T_q"], *r["E"]])
                    self.assertEqual(cfg["dtype"], d["KV"])
                    self.assertEqual(cfg["out_dtype"], r["out_dtype"])
                    self.assertEqual(cfg["width"], r["W"])
                    self.assertEqual(cfg["starts"], r.get("starts"))
                    continue
                self.assertEqual(cfg["dtype"], d["T"])
                if module is quant:
                    self.assertEqual(cfg["shape"], [r["batch"], r["seq_len_kv"], r["kv_group"], r["index_dim"]])
                elif module is write:
                    self.assertEqual(cfg["shape"], [r["N"], r["H_kv"], r["D"]])
                    self.assertEqual(cfg["other_shape"], [r["NP"], r["PS"], r["H_kv"], r["D"]])
                    self.assertEqual(cfg["cache_dtype"], d["KV"])
                else:
                    self.assertEqual(cfg["cache_shape"], [r["NP"], r["PS"], r["DC"] + r["PE"]])
                    self.assertEqual((cfg["shape"], cfg["other_shape"]), ([sum(cfg["lengths"]), r["DC"]],
                                                                          [sum(cfg["lengths"]), r["PE"]]))
                    self.assertEqual((cfg["layout"], cfg["table"], cfg["cache_dtype"], cfg["positions"]),
                                     (r["rope_layout"], d["C"], d["KV"], r["P"]))

    def test_full_sizes(self):
        for module in (gather, write, mla, quant):
            for case in module.CASES:
                for seed in (75, 193):
                    args, ref = module.inputs(case, seed)
                    for variant in module.variants(case):
                        with self.subTest(case=case, variant=variant, seed=seed):
                            if module is gather:
                                args[0].fill_(torch.nan)
                            result = module.build(case, variant)(*args)
                            if module is gather:
                                self.assertIs(result, args[0])
                            module.check(result, ref)
                            del result
                    del args, ref

    def test_quant_floor_and_code_limits(self):
        case = "kv-index-4k-float32"
        x = torch.zeros(quant.CASES[case]["shape"])
        x[0, 0, 0, :4] = torch.tensor([448., -448., 1.0625, -1.1875])
        scales = torch.full(x.shape[:-1], 1e-4) / 448.
        scales[0, 0] = 1.
        codes = x.to(torch.float8_e4m3fn)
        for variant in quant.variants(case):
            result = quant.build(case, variant)(x)
            quant.check(result, (scales, codes))
        changed = codes.clone()
        raw = changed.view(torch.uint8).flatten()
        raw[2] += 1
        quant.check((scales, changed), (scales, codes))
        raw[2] += 1
        with self.assertRaises(AssertionError):
            quant.check((scales, changed), (scales, codes))
        raw[2] -= 2
        raw[0] = 127  # NaN is only one code beyond the maximum finite code.
        with self.assertRaises(AssertionError):
            quant.check((scales, changed), (scales, codes))
        with self.assertRaises(AssertionError):
            quant.check((scales * 1.00001, codes), (scales, codes))

    def test_write_skips_saturation_and_untouched_pages(self):
        case = "qwen3-235b-fp8-fp16-float16-float8_e4m3fn"
        args, _ = write.inputs(case, 75)
        k, v, keys, values, slots, ks, vs = args
        slots[0] = -1
        k[1, 0, :2] = torch.tensor([1000., -1000.])
        expected = keys.clone(), values.clone()
        for dst, src, scale in zip(expected, (k, v), (ks, vs)):
            stored = (src[1:].float() / scale).clamp(-448., 448.).to(dst.dtype)
            dst.view(torch.uint8).flatten(0, 1)[slots[1:]] = stored.view(torch.uint8)
        before = keys.clone(), values.clone()
        for variant in write.variants(case):
            out = write.build(case, variant)(*args)
            write.check(out, expected)
            write.check((keys, values), before)
        with self.assertRaises(AssertionError):
            write.check(out[::-1], expected)

    def test_mla_positions_and_rounding(self):
        case = "odd-tokens-neox-fp8-float16-float8_e4m3fn-float16"
        args, ref = mla.inputs(case, 75)
        self.assertEqual(args[5].tolist(), [0, 1, 2, 0, 1, 2, 3])
        slots, low, high, alternate = ref.rotation
        out = ref.clone()
        raw = out.view(torch.uint8).view(-1, 576)
        for accepted in (low, high, alternate):
            raw[slots, 512:] = accepted.to(out.dtype).view(torch.uint8)
            mla.check(out, ref)
        for row, col in ((0, 575), (slots[0], 0), (slots[0], 512)):
            spoiled = ref.clone()
            spoiled.view(torch.uint8).view(-1, 576)[row, col] = 127
            with self.assertRaises(AssertionError):
                mla.check(spoiled, ref)


if __name__ == "__main__":
    unittest.main()
