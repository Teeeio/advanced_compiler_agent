"""OpenTileIR/Triton EngramDecodeFwdOp: fused projection + gate + dilated conv + SiLU."""
import argparse
import torch
import triton
import triton.language as tl
import torch_npu  # noqa: F401 -- registers torch.npu


@triton.jit
def _engram_fused_kernel(
    e_ptr, h_ptr, state_ptr, wk_ptr, wv_ptr, rms_h_ptr, rms_v_ptr,
    conv_w_ptr, y_ptr, new_state_ptr,
    D_MEM: tl.constexpr, D: tl.constexpr, MAX_CONV_LEN: tl.constexpr,
    W: tl.constexpr, DILATION: tl.constexpr, EPS: tl.constexpr,
    BLOCK_D: tl.constexpr, BLOCK_K: tl.constexpr, TLEN: tl.constexpr,
):
    b = tl.program_id(0)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    h = tl.load(h_ptr + b * D + offs, mask=mask, other=0.0).to(tl.float32)
    wh = tl.load(rms_h_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    wv = tl.load(rms_v_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    rrms_h = tl.rsqrt(tl.sum(tl.where(mask, h * h, 0.0), axis=0) / D + EPS)
    h_norm = h * rrms_h * wh

    offs_k = tl.arange(0, BLOCK_K)
    k_acc = tl.zeros([BLOCK_D], dtype=tl.float32)
    for kb in range(0, tl.cdiv(D_MEM, BLOCK_K)):
        k_idx = kb * BLOCK_K + offs_k
        mk = k_idx < D_MEM
        ev = tl.load(e_ptr + b * D_MEM + k_idx, mask=mk, other=0.0).to(tl.float32)
        w = tl.load(
            wk_ptr + k_idx[:, None] * D + offs[None, :],
            mask=mk[:, None] & mask[None, :],
            other=0.0,
        ).to(tl.float32)
        k_acc += tl.sum(ev[:, None] * w, axis=0)
    k = k_acc.to(h_ptr.dtype.element_ty).to(tl.float32)
    rrms_k = tl.rsqrt(tl.sum(tl.where(mask, k * k, 0.0), axis=0) / D + EPS)
    k_norm = k * rrms_k * wh
    dot = tl.sum(tl.where(mask, h_norm * k_norm, 0.0), axis=0)
    alpha = 1.0 / (1.0 + tl.exp(-(dot / (D ** 0.5))))

    v_acc = tl.zeros([BLOCK_D], dtype=tl.float32)
    for kb in range(0, tl.cdiv(D_MEM, BLOCK_K)):
        k_idx = kb * BLOCK_K + offs_k
        mk = k_idx < D_MEM
        ev = tl.load(e_ptr + b * D_MEM + k_idx, mask=mk, other=0.0).to(tl.float32)
        w = tl.load(
            wv_ptr + k_idx[:, None] * D + offs[None, :],
            mask=mk[:, None] & mask[None, :],
            other=0.0,
        ).to(tl.float32)
        v_acc += tl.sum(ev[:, None] * w, axis=0)
    v_hat = alpha * v_acc
    vh_in = v_hat.to(h_ptr.dtype.element_ty).to(tl.float32)
    rrms_v = tl.rsqrt(tl.sum(tl.where(mask, vh_in * vh_in, 0.0), axis=0) / D + EPS)
    vhat_norm = vh_in * rrms_v * wv

    conv_out = tl.zeros([BLOCK_D], dtype=tl.float32)
    for p in range(W - 1):
        state_idx = MAX_CONV_LEN - (W - 1 - p) * DILATION
        if state_idx >= 0 and state_idx < MAX_CONV_LEN:
            cw = tl.load(conv_w_ptr + p * D + offs, mask=mask, other=0.0).to(tl.float32)
            sv = tl.load(
                state_ptr + (b * MAX_CONV_LEN + state_idx) * D + offs,
                mask=mask,
                other=0.0,
            ).to(tl.float32)
            conv_out += cw * sv
    cw_last = tl.load(conv_w_ptr + (W - 1) * D + offs, mask=mask, other=0.0).to(tl.float32)
    conv_out += cw_last * vhat_norm
    sig = 1.0 / (1.0 + tl.exp(-conv_out))
    y = conv_out * sig + v_hat
    tl.store(y_ptr + b * D + offs, y.to(y_ptr.dtype.element_ty), mask=mask)
    if MAX_CONV_LEN > 1:
        offs_t = tl.arange(0, TLEN)
        mask_t = offs_t < (MAX_CONV_LEN - 1)
        mask_td = mask_t[:, None] & mask[None, :]
        sv2 = tl.load(
            state_ptr + ((b * MAX_CONV_LEN + offs_t[:, None] + 1) * D) + offs[None, :],
            mask=mask_td,
            other=0.0,
        )
        tl.store(
            new_state_ptr + ((b * MAX_CONV_LEN + offs_t[:, None]) * D) + offs[None, :],
            sv2,
            mask=mask_td,
        )
    tl.store(
        new_state_ptr + (b * MAX_CONV_LEN + MAX_CONV_LEN - 1) * D + offs,
        vhat_norm.to(new_state_ptr.dtype.element_ty),
        mask=mask,
    )



@triton.jit
def _engram_fused_batched_kernel(
    e_ptr, h_ptr, state_ptr, wk_ptr, wv_ptr, rms_h_ptr, rms_v_ptr,
    conv_w_ptr, y_ptr, new_state_ptr,
    B_RT: tl.constexpr, MB: tl.constexpr, D_MEM: tl.constexpr, D: tl.constexpr,
    MAX_CONV_LEN: tl.constexpr, W: tl.constexpr, DILATION: tl.constexpr,
    EPS: tl.constexpr, BLOCK_D: tl.constexpr, BLOCK_K: tl.constexpr,
    MBS: tl.constexpr,
):
    offs_m = tl.arange(0, MB)
    offs = tl.arange(0, BLOCK_D)
    mask_m = offs_m < B_RT
    mask_d = offs < D
    h = tl.load(h_ptr + offs_m[:, None] * D + offs[None, :], mask=mask_m[:, None] & mask_d[None, :], other=0.0).to(tl.float32)
    wh = tl.load(rms_h_ptr + offs, mask=mask_d, other=0.0).to(tl.float32)
    wv = tl.load(rms_v_ptr + offs, mask=mask_d, other=0.0).to(tl.float32)
    rrms_h = tl.rsqrt(tl.sum(tl.where(mask_m[:, None] & mask_d[None, :], h * h, 0.0), axis=1) / D + EPS)
    h_norm = h * rrms_h[:, None] * wh[None, :]

    offs_k = tl.arange(0, BLOCK_K)
    k_acc = tl.zeros([MB, BLOCK_D], dtype=tl.float32)
    v_acc = tl.zeros([MB, BLOCK_D], dtype=tl.float32)
    for kb in range(0, tl.cdiv(D_MEM, BLOCK_K)):
        k_idx = kb * BLOCK_K + offs_k
        mk = k_idx < D_MEM
        ev = tl.load(e_ptr + offs_m[:, None] * D_MEM + k_idx[None, :], mask=mask_m[:, None] & mk[None, :], other=0.0)
        wk = tl.load(wk_ptr + k_idx[:, None] * D + offs[None, :], mask=mk[:, None] & mask_d[None, :], other=0.0)
        wv_t = tl.load(wv_ptr + k_idx[:, None] * D + offs[None, :], mask=mk[:, None] & mask_d[None, :], other=0.0)
        k_acc += tl.dot(ev, wk, out_dtype=tl.float32)
        v_acc += tl.dot(ev, wv_t, out_dtype=tl.float32)
    k = k_acc.to(h_ptr.dtype.element_ty).to(tl.float32)
    rrms_k = tl.rsqrt(tl.sum(tl.where(mask_m[:, None] & mask_d[None, :], k * k, 0.0), axis=1) / D + EPS)
    k_norm = k * rrms_k[:, None] * wh[None, :]
    dot = tl.sum(tl.where(mask_m[:, None] & mask_d[None, :], h_norm * k_norm, 0.0), axis=1)
    alpha = 1.0 / (1.0 + tl.exp(-(dot / (D ** 0.5))))
    v_hat = alpha[:, None] * v_acc
    vh_in = v_hat.to(h_ptr.dtype.element_ty).to(tl.float32)
    rrms_v = tl.rsqrt(tl.sum(tl.where(mask_m[:, None] & mask_d[None, :], vh_in * vh_in, 0.0), axis=1) / D + EPS)
    vhat_norm = vh_in * rrms_v[:, None] * wv[None, :]

    conv_out = tl.zeros([MB, BLOCK_D], dtype=tl.float32)
    for p in range(W - 1):
        state_idx = MAX_CONV_LEN - (W - 1 - p) * DILATION
        if state_idx >= 0 and state_idx < MAX_CONV_LEN:
            cw = tl.load(conv_w_ptr + p * D + offs, mask=mask_d, other=0.0).to(tl.float32)
            sv = tl.load(
                state_ptr + (offs_m[:, None] * MAX_CONV_LEN + state_idx) * D + offs[None, :],
                mask=mask_m[:, None] & mask_d[None, :], other=0.0,
            ).to(tl.float32)
            conv_out += cw[None, :] * sv
    cw_last = tl.load(conv_w_ptr + (W - 1) * D + offs, mask=mask_d, other=0.0).to(tl.float32)
    conv_out += cw_last[None, :] * vhat_norm
    sig = 1.0 / (1.0 + tl.exp(-conv_out))
    y = conv_out * sig + v_hat
    tl.store(y_ptr + offs_m[:, None] * D + offs[None, :], y.to(y_ptr.dtype.element_ty), mask=mask_m[:, None] & mask_d[None, :])
    tl.store(
        new_state_ptr + (offs_m[:, None] * MAX_CONV_LEN + MAX_CONV_LEN - 1) * D + offs[None, :],
        vhat_norm.to(new_state_ptr.dtype.element_ty),
        mask=mask_m[:, None] & mask_d[None, :],
    )
    if MAX_CONV_LEN > 1:
        offs_ms = tl.arange(0, MBS)
        mask_ms = (offs_ms < B_RT)[:, None] & mask_d[None, :]
        for s in tl.range(0, MAX_CONV_LEN - 1):
            sv = tl.load(
                state_ptr + ((offs_ms[:, None] * MAX_CONV_LEN + s + 1) * D) + offs[None, :],
                mask=mask_ms, other=0.0,
            )
            tl.store(
                new_state_ptr + ((offs_ms[:, None] * MAX_CONV_LEN + s) * D) + offs[None, :],
                sv.to(new_state_ptr.dtype.element_ty), mask=mask_ms,
            )


def engram_decode(
    e_t, h_t, conv_state, W_K, W_V, rms_w_h, rms_w_v, conv_w,
    max_conv_len=None, dilation=3, eps=1e-6, batch=None, d_mem=None, d=None,
    conv_kernel_size=None,
):
    e_t = e_t.contiguous(); h_t = h_t.contiguous(); conv_state = conv_state.contiguous()
    W_K = W_K.contiguous(); W_V = W_V.contiguous(); rms_w_h = rms_w_h.contiguous()
    rms_w_v = rms_w_v.contiguous(); conv_w = conv_w.contiguous()
    B = e_t.shape[0]; D_MEM = e_t.shape[1]; D = h_t.shape[1]
    if max_conv_len is None:
        max_conv_len = conv_state.shape[1]
    if conv_state.shape[1] != int(max_conv_len):
        raise ValueError("conv_state length must equal max_conv_len")
    max_conv_len = int(max_conv_len)
    W = conv_w.shape[0] if conv_kernel_size is None else int(conv_kernel_size)
    y_t = torch.empty((B, D), dtype=h_t.dtype, device=e_t.device)
    new_conv_state = torch.empty_like(conv_state)
    block_d = triton.next_power_of_2(D)
    block_k = 64 if D == 256 else 32
    if B in (4, 8):
        _engram_fused_batched_kernel[(1,)](
            e_t, h_t, conv_state, W_K, W_V, rms_w_h, rms_w_v, conv_w, y_t, new_conv_state,
            B_RT=B, MB=16, D_MEM=D_MEM, D=D, MAX_CONV_LEN=max_conv_len, W=W,
            DILATION=int(dilation), EPS=float(eps), BLOCK_D=block_d, BLOCK_K=32,
            MBS=triton.next_power_of_2(B), num_warps=4,
        )
    else:
        _engram_fused_kernel[(B,)](
            e_t, h_t, conv_state, W_K, W_V, rms_w_h, rms_w_v, conv_w, y_t, new_conv_state,
            D_MEM=D_MEM, D=D, MAX_CONV_LEN=max_conv_len, W=W, DILATION=int(dilation),
            EPS=float(eps), BLOCK_D=block_d, BLOCK_K=block_k, TLEN=triton.next_power_of_2(max(max_conv_len - 1, 1)), num_warps=4,
        )
    return y_t, new_conv_state


def golden_engram_decode(
    e_t,
    h_t,
    conv_state,
    W_K,
    W_V,
    rms_w_h,
    rms_w_v,
    conv_w,
    max_conv_len,
    dilation,
    eps=1e-6,
):
    """Independent CPU PyTorch reference for EngramDecodeFwdOp."""
    e = e_t.detach().cpu().float()
    h = h_t.detach().cpu().float()
    state = conv_state.detach().cpu().float()
    wk = W_K.detach().cpu().float()
    wv = W_V.detach().cpu().float()
    wh = rms_w_h.detach().cpu().float()
    wv_norm = rms_w_v.detach().cpu().float()
    cw = conv_w.detach().cpu().float()
    dt = h_t.dtype
    B, D = h.shape
    W = cw.shape[0]
    k = (e @ wk).to(dt).float()
    v = e @ wv
    rrms_h = torch.rsqrt(h.square().mean(-1, keepdim=True) + eps)
    rrms_k = torch.rsqrt(k.square().mean(-1, keepdim=True) + eps)
    hn = h * rrms_h * wh
    kn = k * rrms_k * wh
    alpha = torch.sigmoid((hn * kn).sum(-1, keepdim=True) / (D ** 0.5))
    v_hat = alpha * v
    vh = v_hat.to(dt).float()
    rrms_v = torch.rsqrt(vh.square().mean(-1, keepdim=True) + eps)
    vhat_norm = vh * rrms_v * wv_norm
    conv_out = torch.zeros(B, D)
    for p in range(W - 1):
        idx = max_conv_len - (W - 1 - p) * dilation
        if 0 <= idx < max_conv_len:
            conv_out += cw[p].unsqueeze(0) * state[:, idx, :]
    conv_out += cw[W - 1].unsqueeze(0) * vhat_norm
    y = (torch.nn.functional.silu(conv_out) + v_hat).to(dt)
    new_state = torch.cat(
        [conv_state.detach().cpu()[:, 1:, :], vhat_norm.to(dt).unsqueeze(1)], dim=1
    )
    return y, new_state


def _check(B, d_mem, d, max_len, conv_k, dilation, dtype=torch.float16, seed=0):
    dev = torch.device("npu")
    torch.manual_seed(seed)
    e = (torch.randn(B, d_mem, dtype=torch.float32) * 0.1).to(dtype).npu()
    h = torch.randn(B, d, dtype=torch.float32).to(dtype).npu()
    state = (torch.randn(B, max_len, d, dtype=torch.float32) * 0.1).to(dtype).npu()
    wk = (torch.randn(d_mem, d, dtype=torch.float32) * 0.02).to(dtype).npu()
    wv = (torch.randn(d_mem, d, dtype=torch.float32) * 0.02).to(dtype).npu()
    wh = torch.ones(d, dtype=dtype).npu()
    wv_norm = torch.ones(d, dtype=dtype).npu()
    cw = (torch.randn(conv_k, d, dtype=torch.float32) * 0.02).to(dtype).npu()
    h_cpu, c_cpu = h.cpu(), state.cpu()
    y, ns = engram_decode(e, h, state, wk, wv, wh, wv_norm, cw, max_len, dilation)
    yr, nsr = golden_engram_decode(
        e.cpu(), h_cpu, c_cpu, wk.cpu(), wv.cpu(), wh.cpu(), wv_norm.cpu(), cw.cpu(), max_len, dilation
    )
    atol = 0.05 if dtype == torch.float16 else 0.1
    torch.testing.assert_close(y.cpu().float(), yr.float(), atol=atol, rtol=0.05)
    torch.testing.assert_close(ns.cpu().float(), nsr.float(), atol=atol, rtol=0.05)


def run_L0():
    _check(1, 512, 256, 12, 4, 3, seed=1)
    _check(4, 1024, 512, 20, 4, 5, seed=2)
    _check(8, 512, 256, 18, 4, 3, dtype=torch.bfloat16, seed=3)


def run_L1():
    _check(2, 256, 128, 10, 3, 2, seed=4)
    _check(3, 320, 192, 8, 4, 1, seed=5)


def run_L2():
    for _ in range(2):
        _check(4, 1024, 512, 20, 4, 5, seed=6)


def run_boundary():
    _check(1, 64, 64, 6, 4, 1, seed=7)
    _check(1, 128, 96, 7, 3, 2, seed=8)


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
