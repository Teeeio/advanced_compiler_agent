"""Small CPU fixtures for the real TileOPs comparators, not device acceptance data."""
import sys
import unittest
from unittest.mock import patch
from pathlib import Path
from types import SimpleNamespace

import torch
from workloads.attention.fp8_lightning_indexer import FP8LightningIndexerCall
from workloads.attention.topk_select import TopKSelectCall
from workloads.elementwise import ElementwiseCall
from workloads.linear_attention.deltanet import DeltaNetChunkwiseCall
from workloads.sampling import MinPMaskWorkload, SamplingFromProbsWorkload

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "stages"))
from check import CASES, active_case_set, development_cases, seed_for
from tileops_precision import audit, compare_round, compare_three, formal_cases, native_case_gap


def make_case(op, cid, factory, indices):
    rule = development_cases(op, active_case_set(op))[cid]
    call = SimpleNamespace(signature=SimpleNamespace(name=op), indices=indices,
                           tensors=rule["params"], params={})
    return SimpleNamespace(id=cid, _call=call, workload=factory(call))


def compare(op, cid, factory, inputs, actual, gpu, **indices):
    case = make_case(op, cid, factory, indices)
    return compare_round(op, case, inputs, actual, gpu, repeat=1,
                         seed=seed_for(op, cid, active_case_set(op)),
                         gpu_sha256="a" * 64)


class TileOpsCPU(unittest.TestCase):
    def test_add_uses_output_dtype_tolerance(self):
        cid = "cnn-feat-broadcast-float32"
        gpu = torch.tensor([1.0])
        args = ("AddFwdOp", cid, ElementwiseCall, (gpu, torch.zeros_like(gpu)))
        result = compare(*args, gpu + 1.5e-5, gpu)
        self.assertEqual(result["kind"], "exact")
        self.assertEqual((result["case_id"], result["repeat"]), (cid, 1))
        self.assertEqual((result["checked_outputs"], result["total_outputs"]), (1, 1))
        self.assertAlmostEqual(result["max_abs_err"], 1.5e-5, places=7)
        with self.assertRaises((ValueError, AssertionError)):
            compare(*args, gpu + 3e-5, gpu)

    @patch.dict(CASES["AddFwdOp"]["cnn-feat-broadcast-float32"]["params"], output=[[1], "float32"])
    def test_three_rounds_restore_inputs_and_reject_a_single_failure(self):
        op, cid = "AddFwdOp", "cnn-feat-broadcast-float32"
        case = make_case(op, cid, ElementwiseCall, {})
        case_set = active_case_set(op)
        payload = dict(operator=op, case_set=case_set, case_id=cid, seed=seed_for(op, cid, case_set),
                       inputs=(torch.ones(1), torch.ones(1)), outputs=torch.tensor([2.0]))
        rows = compare_three(op, case, payload, torch.Tensor.add_, gpu_sha256="b" * 64)
        self.assertEqual([r["repeat"] for r in rows], [1, 2, 3])
        self.assertEqual(payload["inputs"][0].item(), 1)
        with self.assertRaisesRegex(ValueError, "形状或类型"):
            compare_three(op, case, dict(payload, outputs=torch.ones(2)), torch.Tensor.add_, gpu_sha256="b" * 64)
        errors = iter([0, 0, 1])
        with self.assertRaises((ValueError, AssertionError)):
            compare_three(op, case, payload, lambda x, y: x + y + next(errors), gpu_sha256="b" * 64)
        case._call.tensors = {**case._call.tensors, "output": [[2], "float32"]}
        with self.assertRaisesRegex(ValueError, "原生参数与团队用例不符"):
            compare_three(op, case, payload, torch.Tensor.add_, gpu_sha256="b" * 64)

    def test_min_p_only_allows_boundary_mask_changes(self):
        logits = torch.tensor([[0.0, -1.00005, -2.0]])
        inputs = (logits, torch.tensor([-1.0]).exp())
        args = ("MinPMaskFwdOp", "llama-8b-b1-float32", MinPMaskWorkload, inputs)
        gpu = torch.tensor([[0.0, -torch.inf, -torch.inf]])
        near = torch.tensor([[0.0, -1.00005, -torch.inf]])
        self.assertEqual(compare(*args, near, gpu)["kind"], "custom")
        with self.assertRaises((ValueError, AssertionError)):
            compare(*args, logits, gpu)
        near[0, 0] = -0.0  # Numerically equal, but retained logits must preserve storage bits.
        with self.assertRaises((ValueError, AssertionError)):
            compare(*args, near, gpu)

    def test_topk_accepts_ties_but_not_duplicates_or_wrong_scores(self):
        scores = torch.tensor([3.0, 2.0, 2.0, 1.0]).reshape(1, 1, 4, 1)
        inputs = (scores, torch.tensor([[0]]), torch.tensor([[4]]))
        args = ("TopKSelectFwdOp", "ds-v32-topk-decode-b1", TopKSelectCall, inputs)
        indices = dict(B=1, S=1, S_kv=4, G=1, topk=2)
        gpu = torch.tensor([[[[0, 1]]]], dtype=torch.int32)
        tied = torch.tensor([[[[2, 0]]]], dtype=torch.int32)
        self.assertEqual(compare(*args, tied, gpu, **indices)["kind"], "custom")
        for wrong in ([0, 0], [0, 3], [0, 4]):
            with self.subTest(wrong=wrong), self.assertRaises((ValueError, AssertionError)):
                compare(*args, torch.tensor(wrong, dtype=torch.int32).reshape_as(gpu), gpu, **indices)

    def test_lightning_indexer_normalized_error_and_nonfinite_mask(self):
        args = ("FP8LightningIndexerFwdOp", "chunk-prefill-bfloat16", FP8LightningIndexerCall,
                (torch.ones(1, dtype=torch.bfloat16),))
        indices = dict(B=1, S=1, H=1, D=1, S_kv=2, G=1, clean_logits=True, T="bfloat16")
        gpu = (torch.tensor([1.0, -torch.inf]),)
        actual = (torch.tensor([1.03, -torch.inf]),)
        self.assertEqual(compare(*args, actual, gpu, **indices)["kind"], "custom")
        for wrong in ([1.1, -torch.inf], [1.0, 0.0]):
            with self.subTest(wrong=wrong), self.assertRaises((ValueError, AssertionError)):
                compare(*args, (torch.tensor(wrong),), gpu, **indices)

    def test_valid_token_alone_does_not_prove_sampling(self):
        op, cid = "SamplingFromProbsFwdOp", "ds-v3-b17"
        case = make_case(op, cid, SamplingFromProbsWorkload, {})
        args = (torch.full((17, 4), 0.25), torch.tensor([1]), torch.tensor([0]))
        def constant(probs, seed, offset):
            return torch.ones(probs.shape[0], dtype=torch.int32)
        case_set = active_case_set(op)
        payload = dict(operator=op, case_set=case_set, case_id=cid, seed=seed_for(op, cid, case_set),
                       inputs=args, outputs=constant(*args))
        with self.assertRaises(AssertionError):
            compare_three(op, case, payload, constant, gpu_sha256="b" * 64)

    def test_deltanet_matching_first_output_is_partial(self):
        x = torch.ones(1, dtype=torch.float16)
        with self.assertRaisesRegex(ValueError, "S, Aw, Au, w, u"):
            compare("DeltaNetChunkFwdOp", "train-2k-float16", DeltaNetChunkwiseCall,
                    (x,) * 4, (x,) * 6, x)

    def test_formal_resolution_selects_only_team_cases(self):
        op = "MoEPostPermuteFwdOp"
        rules = development_cases(op, active_case_set(op))
        self.assertEqual((len(rules), len(CASES[op])), (7, 9))
        native = [SimpleNamespace(id=cid) for cid in reversed(CASES[op])]
        api = SimpleNamespace(cases=lambda name: native)
        with patch.dict(sys.modules, {"benchmarks.api": api}):
            self.assertEqual([case.id for case in formal_cases(op)], list(rules))
            missing = next(iter(rules))
            native[:] = [case for case in native if case.id != missing]
            with self.assertRaisesRegex(ValueError, f"缺原生用例 {missing}"):
                formal_cases(op)

    def test_legacy_cumsum_has_the_same_actual_output_contract(self):
        op = "SSDChunkCumsumFwdOp"
        rules = development_cases(op, active_case_set(op))
        self.assertTrue(all(native_case_gap(op, cid, rule) is None for cid, rule in rules.items()))
        cid, rule = next(iter(rules.items()))
        reversed_outputs = dict(reversed(list(rule["outputs"].items())))
        self.assertIn("缺 TileOPs 原生精度适配", native_case_gap(op, cid, dict(rule, outputs=reversed_outputs)))

    def test_round11_rope_covers_query_and_key_and_respects_query_only_case(self):
        op, case_set = "RoPEFwdOp", "rope-round11"
        rules = development_cases(op, case_set)
        available = {case.id: case for case in formal_cases(op)}
        self.assertEqual(list(available), list(rules))
        with patch("workloads.device.set_run_device"):
            self.assertEqual(audit(op)["cases"], 7)
        # Bound CPU thread startup overhead. Both fixtures retain their declared shapes.
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)

        def payload_for(cid):
            p = rules[cid]["params"]
            dtype = getattr(torch, p["dtype"])
            positions = torch.zeros(p["positions_shape"], dtype=getattr(torch, p["position_dtype"]))
            query = torch.zeros(p["query_shape"], dtype=dtype)
            key = torch.zeros(p["key_shape"], dtype=dtype) if p["key_shape"] else None
            table_shape = (p["max_position_embeddings"], p["rotary_dim"] // 2)
            cos, sin = torch.ones(table_shape, dtype=dtype), torch.zeros(table_shape, dtype=dtype)
            outputs = query.clone() if key is None else (query.clone(), key.clone())
            return dict(operator=op, case_set=case_set, case_id=cid, seed=seed_for(op, cid, case_set),
                        inputs=(positions, query, key, cos, sin), outputs=outputs)

        cid = "llama3-8b-decode-b64-bfloat16"
        payload = payload_for(cid)

        def paired(positions, query, key, cos, sin):
            return query, key

        rows = compare_three(op, available[cid], payload, paired, gpu_sha256="b" * 64)
        self.assertEqual([(row["repeat"], row["case_set"], row["checked_outputs"]) for row in rows],
                         [(1, case_set, 2), (2, case_set, 2), (3, case_set, 2)])
        with self.assertRaisesRegex(ValueError, "GPU 数据包与本例不符"):
            compare_three(op, available[cid], dict(payload, case_set=None), paired, gpu_sha256="b" * 64)
        with self.assertRaisesRegex(ValueError, "GPU 参考输出.*key_out"):
            compare_three(op, available[cid], dict(payload, outputs=(payload["outputs"][0], torch.ones(1))),
                          paired, gpu_sha256="b" * 64)
        errors = iter([0, 0, 1])
        with self.assertRaises(AssertionError):
            compare_three(op, available[cid], payload, lambda p, q, k, c, s: (q, k + next(errors)),
                          gpu_sha256="b" * 64)

        cid = "phi-2-query-only-bfloat16"
        payload = payload_for(cid)
        rows = compare_three(op, available[cid], payload, lambda p, q, k, c, s: q, gpu_sha256="b" * 64)
        self.assertEqual([row["checked_outputs"] for row in rows], [1, 1, 1])
        positions, query, _, cos, sin = payload["inputs"]
        wrong_key = dict(payload, inputs=(positions, query, torch.empty(1), cos, sin))
        with self.assertRaisesRegex(ValueError, "可选Round11 输入 key 应为 None"):
            compare_three(op, available[cid], wrong_key, lambda p, q, k, c, s: q, gpu_sha256="b" * 64)
