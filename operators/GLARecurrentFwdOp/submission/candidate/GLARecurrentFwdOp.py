"""OpenTileIR/Triton GLARecurrentFwdOp single-step gated linear attention decode."""
import argparse
import torch
import triton
import triton.language as tl
import torch_npu  # noqa: F401 -- registers torch.npu


@triton.jit
def _gla_recurrent_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    gk_ptr,
    state_ptr,
    o_ptr,
    ns_ptr,
    DK,
    DV,
    scale,
    DK_PAD: tl.constexpr,
    DV_BLOCK: tl.constexpr,
    ROUND_READOUT: tl.constexpr,
):
    bh = tl.program_id(0)
    vb = tl.program_id(1)
    bh64 = bh.to(tl.int64)
    dk = tl.arange(0, DK_PAD)
    dv = vb * DV_BLOCK + tl.arange(0, DV_BLOCK)
    dmask = dk < DK
    vmask = dv < DV
    smask = dmask[:, None] & vmask[None, :]
    vec_off = bh64 * DK + dk
    o_off = bh64 * DV + dv
    state_off = bh64 * DK * DV + dk[:, None] * DV + dv[None, :]
    q = tl.load(q_ptr + vec_off, mask=dmask, other=0.0).to(tl.float32)
    k = tl.load(k_ptr + vec_off, mask=dmask, other=0.0).to(tl.float32)
    g = tl.load(gk_ptr + vec_off, mask=dmask, other=0.0).to(tl.float32)
    vv = tl.load(v_ptr + o_off, mask=vmask, other=0.0).to(tl.float32)
    st = tl.load(state_ptr + state_off, mask=smask, other=0.0).to(tl.float32)
    alpha = tl.exp(g)
    ns = alpha[:, None] * st + k[:, None] * vv[None, :]
    ns_out = ns.to(ns_ptr.dtype.element_ty)
    tl.store(ns_ptr + state_off, ns_out, mask=smask)
    if ROUND_READOUT:
        o = scale * tl.sum(q[:, None] * ns_out.to(tl.float32), axis=0)
    else:
        o = scale * tl.sum(q[:, None] * ns, axis=0)
    tl.store(o_ptr + o_off, o.to(o_ptr.dtype.element_ty), mask=vmask)


def gla_recurrent(q, k, v, gk, state, scale=-1.0, dv_block=None):
    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()
    gk = gk.contiguous()
    state = state.contiguous()
    B, H, DK = q.shape
    DV = v.shape[-1]
    if scale is None or scale <= 0:
        scale = DK ** -0.5
    if dv_block is None:
        if DV == 128 and B * H >= 256 and H % 16 == 0:
            dv_block = 128
        else:
            dv_block = 64
    round_readout = (DV == 128 and dv_block == 128)
    o = torch.empty((B, H, DV), dtype=q.dtype, device=q.device)
    ns = torch.empty_like(state)
    dk_pad = 1 << (DK - 1).bit_length()
    grid = (B * H, triton.cdiv(DV, dv_block))
    _gla_recurrent_kernel[grid](
        q, k, v, gk, state, o, ns,
        DK, DV, float(scale),
        DK_PAD=dk_pad, DV_BLOCK=dv_block, ROUND_READOUT=round_readout, num_warps=4,
    )
    return o, ns


def golden_gla_recurrent(q, k, v, gk, state, scale=-1.0):
    """Independent CPU PyTorch float32 reference."""
    qf = torch.as_tensor(q.detach().cpu(), dtype=torch.float32)
    kf = torch.as_tensor(k.detach().cpu(), dtype=torch.float32)
    vf = torch.as_tensor(v.detach().cpu(), dtype=torch.float32)
    gf = torch.as_tensor(gk.detach().cpu(), dtype=torch.float32)
    sf = torch.as_tensor(state.detach().cpu(), dtype=torch.float32)
    DK = qf.shape[-1]
    if scale is None or scale <= 0:
        scale = DK ** -0.5
    alpha = torch.exp(gf)
    ns = torch.add(alpha.unsqueeze(-1) * sf, kf.unsqueeze(-1) * vf.unsqueeze(-2))
    o = float(scale) * torch.einsum("bhk,bhkv->bhv", qf, ns)
    return o.to(q.dtype), ns.to(q.dtype)


def _check(B, H, DK=128, DV=128, dtype=torch.bfloat16, seed=0):
    dev = torch.device("npu")
    torch.manual_seed(seed)
    q = (torch.randn(B, H, DK) * 0.1).to(dtype).to(dev)
    k = (torch.randn(B, H, DK) * 0.1).to(dtype).to(dev)
    v = (torch.randn(B, H, DV) * 0.1).to(dtype).to(dev)
    gk = (-torch.rand(B, H, DK)).to(dtype).to(dev)
    st = (torch.randn(B, H, DK, DV) * 0.1).to(dtype).to(dev)
    o, ns = gla_recurrent(q, k, v, gk, st)
    go, gns = golden_gla_recurrent(q, k, v, gk, st)
    torch.testing.assert_close(o.cpu().float(), go.float(), atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(ns.cpu().float(), gns.float(), atol=1e-2, rtol=1e-2)


def run_L0():
    _check(1, 8, seed=1)


def run_L1():
    _check(1, 64, seed=2)
    _check(8, 32, seed=3)


def run_L2():
    for B, H in ((1, 16), (1, 32), (1, 48), (8, 48), (8, 64)):
        _check(B, H, seed=4)


def run_boundary():
    _check(1, 2, DK=128, DV=96, seed=5)
    _check(1, 2, DK=96, DV=130, seed=6)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--level", choices=["L0", "L1", "L2", "boundary", "all"], default="L0")
    args = parser.parse_args()
    table = {"L0": run_L0, "L1": run_L1, "L2": run_L2, "boundary": run_boundary}
    if args.level == "all":
        for fn in table.values():
            fn()
    else:
        table[args.level]()
    print("[PRECISION_PASS]")
