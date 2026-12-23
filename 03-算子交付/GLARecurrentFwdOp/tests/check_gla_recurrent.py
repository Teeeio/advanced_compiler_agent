import torch
import torch_npu  # noqa: F401

torch.manual_seed(0)

from workloads.device import set_run_device
set_run_device("npu")

from tileops.ops import GLARecurrentFwdOp
from workloads.linear_attention.gla import gla_decode_torch

SCALE = 0.08838834764831845
CASES = [(1, 8), (1, 16), (1, 32), (1, 48), (1, 64), (8, 32), (8, 48), (8, 64)]


def run_case(B, H, DK, DV, dtype, scale):
    q = torch.randn(B, H, DK, device="npu", dtype=dtype) * 0.1
    k = torch.randn(B, H, DK, device="npu", dtype=dtype) * 0.1
    v = torch.randn(B, H, DV, device="npu", dtype=dtype) * 0.1
    gk = -torch.rand(B, H, DK, device="npu", dtype=dtype)
    state = torch.randn(B, H, DK, DV, device="npu", dtype=dtype) * 0.1

    op = GLARecurrentFwdOp(scale=scale)
    o, ns = op(q, k, v, gk, state)

    ref_o, ref_ns = gla_decode_torch(q, k, v, gk, state, scale)
    ref_o = ref_o.to(dtype)
    ref_ns = ref_ns.to(dtype)

    oe = (o.float() - ref_o.float()).abs().max().item()
    nse = (ns.float() - ref_ns.float()).abs().max().item()
    oe_rel = (o.float() - ref_o.float()).abs().div(ref_o.float().abs() + 1e-6).max().item()
    tol = 0.003
    ok = oe <= tol and nse <= tol
    print(
        f"B={B:2d} H={H:2d}  o_max_abs={oe:.2e}  ns_max_abs={nse:.2e}  "
        f"o_max_rel={oe_rel:.2e}  {'PASS' if ok else 'FAIL'}",
        flush=True,
    )
    return ok


if __name__ == "__main__":
    allok = True
    for B, H in CASES:
        try:
            allok &= run_case(B, H, 128, 128, torch.bfloat16, SCALE)
        except Exception as e:
            print(f"B={B} H={H}: EXCEPTION {type(e).__name__}: {e}", flush=True)
            allok = False
    print("ALL PASS" if allok else "SOME FAILED", flush=True)
