"""OpenTileIR/Triton implementation of DeltaNetRecurrentFwdOp.

Loads are issued before any fp32 conversion (fewer outlined vector scopes) and
the 128-column state is split into two 64-column programs per head so small
batches occupy more vector cores.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _deltanet_recurrent_kernel(
    q_ptr, k_ptr, v_ptr, beta_ptr, state_ptr, o_ptr, new_state_ptr,
    DK: tl.constexpr, DV: tl.constexpr, DVT: tl.constexpr,
):
    pid = tl.program_id(0)
    nvt: tl.constexpr = DV // DVT
    bh = pid // nvt
    vt = pid % nvt
    dk = tl.arange(0, DK)
    dv = vt * DVT + tl.arange(0, DVT)
    s_off = bh.to(tl.int64) * (DK * DV)
    s_b = tl.load(state_ptr + s_off + dk[:, None] * DV + dv[None, :])
    q_b = tl.load(q_ptr + bh.to(tl.int64) * DK + dk)
    k_b = tl.load(k_ptr + bh.to(tl.int64) * DK + dk)
    v_b = tl.load(v_ptr + bh.to(tl.int64) * DV + dv)
    b_b = tl.load(beta_ptr + bh)
    s = s_b.to(tl.float32)
    qv = q_b.to(tl.float32)
    kv = k_b.to(tl.float32)
    vv = v_b.to(tl.float32)
    beta = b_b.to(tl.float32)

    old_val = tl.sum(s * kv[:, None], axis=0)
    o_inter = tl.sum(s * qv[:, None], axis=0)
    qk = tl.sum(qv * kv, axis=0)
    v_new = beta * (vv - old_val)
    out = o_inter + qk * v_new
    ns = s + kv[:, None] * v_new[None, :]

    tl.store(o_ptr + bh.to(tl.int64) * DV + dv, out)
    tl.store(new_state_ptr + s_off + dk[:, None] * DV + dv[None, :], ns)


@triton.jit
def _deltanet_recurrent_full_kernel(
    q_ptr, k_ptr, v_ptr, beta_ptr, state_ptr, o_ptr, new_state_ptr,
    DK: tl.constexpr, DV: tl.constexpr,
):
    pid = tl.program_id(0)
    dk = tl.arange(0, DK)
    dv = tl.arange(0, DV)
    s_off = pid.to(tl.int64) * (DK * DV)
    s_b = tl.load(state_ptr + s_off + dk[:, None] * DV + dv[None, :])
    q_b = tl.load(q_ptr + pid.to(tl.int64) * DK + dk)
    k_b = tl.load(k_ptr + pid.to(tl.int64) * DK + dk)
    v_b = tl.load(v_ptr + pid.to(tl.int64) * DV + dv)
    b_b = tl.load(beta_ptr + pid)
    s = s_b.to(tl.float32)
    qv = q_b.to(tl.float32)
    kv = k_b.to(tl.float32)
    vv = v_b.to(tl.float32)
    beta = b_b.to(tl.float32)

    old_val = tl.sum(s * kv[:, None], axis=0)
    o_inter = tl.sum(s * qv[:, None], axis=0)
    qk = tl.sum(qv * kv, axis=0)
    v_new = beta * (vv - old_val)
    out = o_inter + qk * v_new
    ns = s + kv[:, None] * v_new[None, :]

    tl.store(o_ptr + pid.to(tl.int64) * DV + dv, out)
    tl.store(new_state_ptr + s_off + dk[:, None] * DV + dv[None, :], ns)


def deltanet_recurrent(q, k, v, beta, state):
    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()
    beta = beta.contiguous()
    state = state.contiguous()
    B, H, DK = q.shape
    DV = v.shape[-1]
    o = torch.empty((B, H, DV), dtype=q.dtype, device=q.device)
    new_state = torch.empty((B, H, DK, DV), dtype=q.dtype, device=q.device)
    if B * H in (32, 48) or DV % 64 != 0 or DV < 64:
        _deltanet_recurrent_full_kernel[(B * H,)](
            q, k, v, beta, state, o, new_state, DK, DV, num_warps=4,
        )
    else:
        DVT = 64
        _deltanet_recurrent_kernel[(B * H * (DV // DVT),)](
            q, k, v, beta, state, o, new_state, DK, DV, DVT, num_warps=4,
        )
    return o, new_state
