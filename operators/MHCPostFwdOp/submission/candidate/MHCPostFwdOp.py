"""OpenTileIR/Triton MHCPostFwdOp: out = fp32(h_post) * fp32(x_layer_out) + fp32(x_res)."""
import argparse
import torch
import triton
import triton.language as tl
import torch_npu  # noqa: F401 -- registers torch.npu


@triton.jit
def _mhc_post_kernel(
    x_layer_ptr,
    h_post_ptr,
    x_res_ptr,
    out_ptr,
    C_X,
    N_EXPAND,
    BLOCK: tl.constexpr,
):
    b = tl.program_id(0)
    e = tl.program_id(1)
    cb = tl.program_id(2)
    offs = cb * BLOCK + tl.arange(0, BLOCK)
    mask = offs < C_X
    x = tl.load(x_layer_ptr + b * C_X + offs, mask=mask, other=0.0).to(tl.float32)
    h = tl.load(h_post_ptr + b * N_EXPAND + e).to(tl.float32)
    out_off = (b * N_EXPAND + e) * C_X + offs
    r = tl.load(x_res_ptr + out_off, mask=mask, other=0.0).to(tl.float32)
    o = h * x + r
    tl.store(out_ptr + out_off, o.to(out_ptr.dtype.element_ty), mask=mask)


def mhc_post(x_layer_out, h_post, x_res, block=512):
    x_layer_out = x_layer_out.contiguous()
    h_post = h_post.contiguous()
    x_res = x_res.contiguous()
    if x_layer_out.ndim != 2 or h_post.ndim != 2 or x_res.ndim != 2:
        raise ValueError("MHCPost expects 2D inputs")
    B, C_X = x_layer_out.shape
    if h_post.shape[0] != B or x_res.shape != (B, h_post.shape[1] * C_X):
        raise ValueError("MHCPost shape mismatch")
    N_EXPAND = h_post.shape[1]
    out = torch.empty_like(x_res)
    if B == 0 or N_EXPAND == 0 or C_X == 0:
        return out
    grid = (B, N_EXPAND, triton.cdiv(C_X, block))
    _mhc_post_kernel[grid](
        x_layer_out,
        h_post,
        x_res,
        out,
        C_X,
        N_EXPAND,
        BLOCK=block,
        num_warps=4,
    )
    return out


def golden_mhc_post(x_layer_out, h_post, x_res):
    """Independent CPU PyTorch reference for MHCPostFwdOp."""
    x = torch.as_tensor(x_layer_out.detach().cpu(), dtype=torch.float32)
    h = torch.as_tensor(h_post.detach().cpu(), dtype=torch.float32)
    r = torch.as_tensor(x_res.detach().cpu(), dtype=torch.float32)
    B, C = x.shape
    N = h.shape[1]
    out = torch.add(torch.mul(h.unsqueeze(2), x.unsqueeze(1)).reshape(B, N * C), r)
    return torch.as_tensor(out, dtype=torch.bfloat16)


def _check(B, N, C, dtype=torch.bfloat16, seed=0):
    dev = torch.device("npu")
    torch.manual_seed(seed)
    x = torch.randn(B, C, dtype=torch.float32).to(dtype).to(dev)
    h = torch.randn(B, N, dtype=torch.float32).to(dev)
    r = torch.randn(B, N * C, dtype=torch.float32).to(dtype).to(dev)
    out = mhc_post(x, h, r).cpu()
    ref = golden_mhc_post(x.cpu(), h.cpu(), r.cpu())
    assert out.dtype == ref.dtype and out.shape == ref.shape
    torch.testing.assert_close(out.float(), ref.float(), atol=1e-2, rtol=1e-2)


def run_L0():
    _check(1, 4, 1280, seed=1)
    _check(2, 4, 1920, seed=2)
    _check(4, 4, 2560, seed=3)


def run_L1():
    _check(3, 3, 257, seed=4)
    _check(2, 5, 1023, seed=5)


def run_L2():
    for _ in range(3):
        _check(4, 4, 2560, seed=6)


def run_boundary():
    _check(1, 1, 1, seed=7)
    _check(1, 4, 255, seed=8)
    _check(1, 4, 257, seed=9)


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
