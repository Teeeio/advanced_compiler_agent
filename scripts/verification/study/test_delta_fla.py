"""DeltaNet FLA 诊断的清单、输入、递推、调用参数及原校验器一致性。"""
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

import torch
import yaml

if __package__:
    from . import delta_fla as delta
else:
    import delta_fla as delta


ROOT = Path(__file__).resolve().parents[3]


class TestDeltaFLA(unittest.TestCase):
    def test_identity(self):
        ledger = ROOT / "scripts/verification/ledger/data/base.json"
        results = json.loads(ledger.read_bytes())["byOp"][delta.OP]["cases"]
        self.assertCountEqual(delta.CASES, [row["name"] for row in results])
        path = ROOT / "TileOPs-ascend950/src/tileops/manifest/spec/linear_attention.yaml"
        rows = yaml.safe_load(path.read_text("utf-8"))[delta.OP]["workloads"]
        self.assertCountEqual(delta.CASES, [r["label"] + "-" + d["T"] for r in rows for d in r["dtype_cases"]])
        for case, cfg in delta.CASES.items():
            label, dtype = case.rsplit("-", 1)
            row = next(r for r in rows if r["label"] == label)
            self.assertEqual(cfg["shape"], [row[k] for k in ("B", "S", "H", "K")])
            self.assertEqual(row["V"], row["K"])
            self.assertEqual(cfg["dtype"], dtype)
            self.assertIsNone(row.get("scale"))
            self.assertEqual(cfg["l2norm"], bool(row.get("use_qk_l2norm_in_kernel")))
            some = row.get("some", [])
            self.assertEqual(cfg["initial"], "initial_state" in some)
            self.assertEqual(cfg["packed"], "cu_seqlens" in some)
            self.assertEqual(cfg["cpu_offsets"], "cu_seqlens_cpu" in some)
            lengths = row.get("seq_lens")
            self.assertEqual(cfg["lengths"], [1024] * 4 if lengths == "repeat(1024, 4)" else lengths)

    def test_recurrence_and_packed_boundaries(self):
        for case in ("varlen-ragged-bfloat16", "prefill-l2norm-ragged-bfloat16",
                     "decode-continued-float16", "decode-fresh-bfloat16"):
            cfg = delta.CASES[case]
            lengths = [1, 4, 2] if cfg["packed"] else [1, 1, 1]
            shape = [1, sum(lengths), 2, 8] if cfg["packed"] else [3, 1, 2, 8]
            with self.subTest(case=case), patch.dict(cfg, shape=shape, lengths=lengths if cfg["packed"] else None):
                first, _ = delta.inputs(case, 75)
                args, ref = delta.inputs(case, 193)
                self.assertEqual(len(args), 7)
                self.assertTrue(all(not torch.equal(x, y) for x, y in zip(first[:4], args[:4])))
                q, k, v, beta, initial, cu, host = args
                if cfg["packed"]:
                    self.assertEqual(cu.tolist(), [0, 1, 5, 7])
                    self.assertEqual(cu.dtype, torch.int64)
                if cfg["cpu_offsets"]:
                    self.assertEqual(delta.CPU_INPUTS, (6,))
                    self.assertTrue(torch.equal(host, cu))
                    self.assertNotEqual(host.data_ptr(), cu.data_ptr())
                else:
                    self.assertIsNone(host)
                # 另一种求值顺序：先更新状态，再从新状态读出结果。
                state = initial.clone() if initial is not None else torch.zeros(3, 2, 8, 8)
                y = []
                for i, count in enumerate(lengths):
                    for _ in range(count):
                        t = len(y)
                        qt, kt, vt = (x.view(-1, 2, 8)[t].float() for x in (q, k, v))
                        if cfg["l2norm"]:
                            qt, kt = (x / (x.square().sum(-1, keepdim=True) + 1e-6).sqrt() for x in (qt, kt))
                        old = (state[i] * kt[..., None]).sum(1)
                        residual = (vt - old) * beta.view(-1, 2)[t, :, None].float()
                        state[i] += kt[..., None] * residual[:, None, :]
                        y.append((state[i] * qt[..., None]).sum(1) * 8**-.5)
                result = torch.stack(y).reshape_as(v).to(v.dtype), state
                delta.check(result, ref)
                self.assertEqual(ref[0].dtype, q.dtype)
                self.assertEqual(ref[1].dtype, torch.float32)
                with self.assertRaises(AssertionError):
                    delta.check((ref[0], ref[1].bfloat16()), ref)

    def test_fla_dispatch_and_offsets_snapshot(self):
        for case in (*delta.SMOKE, "varlen-4x1k-bfloat16"):
            cfg = delta.CASES[case]
            q = torch.zeros(1, cfg["shape"][1], 1, 1)
            offsets = torch.tensor([0, 1024, 2048, 3072, 4096]) if cfg["packed"] else None
            module = Mock()
            with patch.dict(sys.modules, {"fla.ops.delta_rule": module}):
                delta.oracle(case, q, q, q, q[..., 0], None, offsets, offsets)
            fn = module.fused_recurrent_delta_rule if q.shape[1] == 1 else module.chunk_delta_rule
            fn.assert_called_once()
            self.assertEqual(len(module.mock_calls), 1)
            kwargs = fn.call_args.kwargs
            snapshot = kwargs.pop("cu_seqlens")
            self.assertEqual(kwargs, dict(initial_state=None, scale=None, output_final_state=True,
                                          use_qk_l2norm_in_kernel=cfg["l2norm"]))
            if offsets is not None:
                self.assertTrue(torch.equal(snapshot, offsets))
                self.assertNotEqual(snapshot.data_ptr(), offsets.data_ptr())
            else:
                self.assertIsNone(snapshot)

    def test_rounding_state_and_normalized_error(self):
        _, ref = delta.inputs(delta.SMOKE[0], 75)
        upper = torch.full_like(ref[0], float("inf"))
        adjacent = torch.nextafter(ref[0], upper)
        delta.check((adjacent, ref[1]), ref)
        with self.assertRaises(AssertionError):
            delta.check((torch.nextafter(adjacent, upper), ref[1]), ref)
        with self.assertRaises(AssertionError):
            delta.check((ref[0], ref[1] + 1e-6), ref)
        for i in (0, 1):
            reference = (torch.full((1, 2, 1, 4), 1e-4, dtype=torch.bfloat16), torch.full((1, 1, 4, 4), 1e-4))
            bad = list(reference)
            bad[i] = torch.zeros_like(reference[i])
            with self.assertRaisesRegex(AssertionError, "normalized"):
                delta.check(bad, reference)


def replay():
    """原 18 项的双种子生成器及校验器回放，不导入或运行 FLA。"""
    tree = ROOT / "TileOPs-ascend950"
    sys.path[:0] = [str(tree / "src"), str(tree)]
    from tileops.manifest import load_adts, load_manifest
    from tileops.manifest.workload import entry_plan, instantiate
    from workloads.linear_attention.deltanet import DeltaNetFwdCall

    entry = load_manifest()[delta.OP]
    plan = entry_plan(delta.OP, entry, load_adts(), resolve=False)
    for case in delta.CASES:
        label, dtype = case.rsplit("-", 1)
        row = next(r for r in entry["workloads"] if r["label"] == label)
        ref = DeltaNetFwdCall(instantiate(plan, row, {"T": dtype}), device="cpu")
        for seed in (75, 193):
            torch.manual_seed(seed)
            source = ref.gen_inputs()
            args, target = delta.inputs(case, seed)
            assert all(a is b if b is None else torch.equal(a, b) for a, b in zip(args, source, strict=True))
            validate = ref.verification(*source).validator
            for validator in (validate, delta.check):
                validator(target, target)
                for index in (0, 1):
                    bad = list(target)
                    bad[index] = bad[index].clone()
                    bad[index].flatten()[0] += 1
                    with unittest.TestCase().assertRaises(AssertionError):
                        validator(bad, target)
        print(case, "matched inputs and validation paths for 75 and 193", flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] == "replay":
        replay()
    else:
        unittest.main()
