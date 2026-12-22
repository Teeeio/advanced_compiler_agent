"""Offline checks for GLAFwdOp. No FLA installation or device is used here."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch
import yaml

if __package__:
    from . import gla_fla as study
else:
    import gla_fla as study

ROOT = Path(__file__).resolve().parents[3]
TREE = ROOT / "TileOPs-ascend950"


class TestGLA(unittest.TestCase):
    def test_manifest_contract(self):
        spec = TREE / "src/tileops/manifest/spec/linear_attention.yaml"
        rows = yaml.safe_load(spec.read_text("utf8"))[study.OP]["workloads"]
        ledger = ROOT / "scripts/verification/ledger/data/base.json"
        names = json.loads(ledger.read_bytes())["byOp"][study.OP]["cases"]
        self.assertEqual(list(study.CASES), [r["name"] for r in names])
        self.assertEqual(study.CPU_INPUTS, (6,))
        for (name, cfg), row in zip(study.CASES.items(), rows, strict=True):
            dtype = row["dtype_cases"][0]["T"]
            self.assertEqual(name, f"{row['label']}-{dtype}")
            self.assertEqual(cfg["dtype"], dtype)
            self.assertEqual(cfg["shape"], [row[k] for k in ("B", "S", "H", "K")])
            options = row.get("some", [])
            self.assertEqual(cfg["initial"], "initial_state" in options)
            self.assertEqual(cfg["packed"], "cu_seqlens" in options)
            self.assertEqual(cfg["cpu_offsets"], "cu_seqlens_cpu" in options)
            self.assertEqual(cfg["scale"], row.get("scale", row["K"] ** -.5))
            lengths = row.get("seq_lens")
            if lengths == "repeat(1024, 4)":
                lengths = [1024] * 4
            self.assertEqual(cfg["lengths"], lengths)
            n = len(lengths) if lengths else row["B"]
            self.assertEqual(cfg["state_shape"], [n, row["H"], row["K"], row["V"]])

    def test_oracle_dispatch_and_private_offsets(self):
        # Check dispatch and parameters only. The two mocks do not emulate FLA.
        fake = SimpleNamespace(chunk_gla=Mock(), fused_recurrent_gla=Mock())
        with patch.dict(sys.modules, {"fla.ops.gla": fake}):
            for name, cfg in study.CASES.items():
                step = cfg["shape"][1] == 1
                q = torch.empty(1, 1 if step else 2, 1, 1)
                initial = torch.ones(1) if cfg["initial"] else None
                cu = torch.tensor([0, 2]) if cfg["packed"] else None
                cpu = cu.clone() if cfg["cpu_offsets"] else None
                result = study.oracle(name, q, q, q, q, initial, cu, cpu)
                fn = fake.fused_recurrent_gla if step else fake.chunk_gla
                self.assertIs(result, fn.return_value)
                kw = fn.call_args.kwargs
                self.assertTrue(kw["output_final_state"])
                self.assertEqual(kw["scale"], cfg["scale"])
                self.assertIs(kw["initial_state"], initial)
                self.assertEqual("cu_seqlens_cpu" in kw, not step)
                for key, source in (("cu_seqlens", cu), ("cu_seqlens_cpu", cpu)):
                    if source is None:
                        self.assertIsNone(kw.get(key))
                    else:
                        self.assertTrue(torch.equal(kw[key], source))
                        self.assertNotEqual(kw[key].data_ptr(), source.data_ptr())

    def test_decode_and_prefill_limits(self):
        state = torch.zeros(1, 1, 1, 1)
        for kind in (torch.float16, torch.bfloat16):
            y = torch.ones(1, 1, 1, 1, dtype=kind)
            to = torch.full_like(y, 2.)
            one = torch.nextafter(y, to)
            study.check((one, state + 2.9e-7), (y, state))
            with self.assertRaises(AssertionError):
                study.check((torch.nextafter(one, to), state), (y, state))
            with self.assertRaises(AssertionError):
                study.check((y, state + 3.1e-7), (y, state))
            with self.assertRaises(AssertionError):
                study.check((y.float(), state), (y, state))
            out = torch.zeros(1, 2, 1, 1, dtype=kind)
            tol, state_tol = (.001, .0025) if kind == torch.float16 else (.016, .016)
            study.check((out + tol * .99, state + state_tol * .99), (out, state))
            with self.assertRaises(AssertionError):
                study.check((out + tol * 1.01, state), (out, state))
            with self.assertRaises(AssertionError):
                study.check((out, state + state_tol * 1.01), (out, state))

    def test_single_step_and_packed_reset(self):
        name = "varlen-ragged-float16"
        with patch.dict(study.CASES[name], shape=[1, 4, 2, 8], state_shape=[2, 2, 8, 8], lengths=[1, 3]):
            args, (output, final) = study.inputs(name, 75)
            q, k, v, gate, initial, cu, host = args
            self.assertEqual(cu.tolist(), [0, 1, 4])
            self.assertIsNone(host)
            for seq, t in enumerate((0, 1)):
                step = initial[seq] * gate[0, t].float().exp().unsqueeze(-1)
                step += k[0, t].float().unsqueeze(-1) * v[0, t].float().unsqueeze(-2)
                first = torch.einsum("hk,hkv->hv", q[0, t].float() * study.CASES[name]["scale"], step)
                torch.testing.assert_close(first.half(), output[0, t])
                if seq == 0:
                    torch.testing.assert_close(final[seq], step)


def replay():
    """Run all full CPU workloads against the source FP64 recurrence and numerical checks."""
    sys.path[:0] = [str(TREE / "src"), str(TREE)]
    from tileops.manifest import load_adts, load_manifest
    from tileops.manifest.workload import entry_plan, instantiate
    from workloads.linear_attention.gla import GLAFwdCall, gla_fwd_recurrent_torch
    from workloads.numerics import compare_outputs

    entry = load_manifest()[study.OP]
    plan = entry_plan(study.OP, entry, load_adts(), resolve=False)
    for row in entry["workloads"]:
        call = instantiate(plan, row, row["dtype_cases"][0])
        work = GLAFwdCall(call, device="cpu")
        case = call.case_id
        for seed in (75, 193):
            torch.random.default_generator.manual_seed(seed)
            args, actual = study.inputs(case, seed)
            for a, b in zip(args, work.gen_inputs(), strict=True):
                if a is None:
                    assert b is None
                else:
                    assert a.dtype == b.dtype and torch.equal(a, b)
            q, k, v, g, initial, cu, _ = args
            scale = call.indices["scale"]
            bounds = cu.tolist() if cu is not None else [0, q.size(1)]
            segments = []
            for i, (start, stop) in enumerate(zip(bounds, bounds[1:])):
                init = initial[i:i+1] if cu is not None and initial is not None else initial
                part = [t[:, start:stop] for t in (q, k, v, g)]
                segments.append(gla_fwd_recurrent_torch(*part, scale if scale is not None else q.size(-1)**-.5, init))
            ref = torch.cat([y for y, state in segments], 1).to(q.dtype), torch.cat([s for _, s in segments])
            study.check(actual, ref)
            result = compare_outputs(actual, ref, work.verification(*args))
            assert result.checked_outputs == 2
            print(case, seed, result.max_abs_err, "passed", flush=True)


if __name__ == "__main__":
    replay()
