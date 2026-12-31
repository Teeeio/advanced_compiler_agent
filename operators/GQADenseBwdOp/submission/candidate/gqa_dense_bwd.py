"""OpenTileIR/Triton GQADenseBwdOp (causal, dense BSHD, D=128).

For aligned causal inputs, share the rounded dS blocks between dK and dQ.
Store just the lower block triangle, including the masked diagonal.
"""
import torch
import triton
import triton.language as tl




@triton.jit
def _delta_fast_kernel(do_ptr, o_ptr, delta_ptr, S, H, D: tl.constexpr, BS: tl.constexpr):
    pid = tl.program_id(0)
    nb = S // BS
    bh = pid // nb
    sb = pid % nb
    b = bh // H
    h = bh % H
    s = sb * BS + tl.arange(0, BS)
    d = tl.arange(0, D)
    stride = H * D
    base = (b * S * H + h) * D
    off = s[:, None] * stride + base + d[None, :]
    do_t = tl.load(do_ptr + off).to(tl.float32)
    o_t = tl.load(o_ptr + off).to(tl.float32)
    val = tl.sum(do_t * o_t, axis=1)
    tl.store(delta_ptr + bh * S + s, val)


@triton.jit
def _dq_from_ds_kernel(
    ds_ptr, k_ptr, dq_ptr, S, H, H_kv,
    D: tl.constexpr, BS: tl.constexpr, GROUP: tl.constexpr,
):
    pid = tl.program_id(0)
    nq = S // BS
    bh = pid // nq
    qb = pid % nq
    b = bh // H
    h = bh % H
    kv_base = (b * S * H_kv + h // GROUP) * D
    # Each (batch, query head) owns a triangle in query-major order.
    first = bh * (nq * (nq + 1) // 2) + qb * (qb + 1) // 2
    i = tl.arange(0, BS)
    d = tl.arange(0, D)
    ds_off = i[:, None] * BS + i[None, :]
    acc = tl.zeros((BS, D), tl.float32)
    for kb in tl.range(0, qb + 1):
        cols = kb * BS + i
        kv_off = cols[:, None] * (H_kv * D) + kv_base + d[None, :]
        k_tile = tl.load(k_ptr + kv_off)
        ds = tl.load(ds_ptr + (first + kb) * (BS * BS) + ds_off)
        acc += tl.dot(ds, k_tile)
    rows = qb * BS + i
    q_off = rows[:, None] * (H * D) + (b * S * H + h) * D + d[None, :]
    tl.store(dq_ptr + q_off, acc)


@triton.jit
def _dkdv_fast_kernel(
    q_ptr, k_ptr, v_ptr, do_ptr, lse_ptr, delta_ptr, dk_ptr, dv_ptr,
    S, H, H_kv, D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
    GROUP: tl.constexpr, SCALE: tl.constexpr, IS_CAUSAL: tl.constexpr, USE_HALF_DK: tl.constexpr, ds_ptr=None,
):
    pid = tl.program_id(0)
    nk = S // BN
    bkh = pid // nk
    # Reverse the key traversal for every second pair of (batch, KV head).
    # Within each head this is a bijection. Query order and reduction stay unchanged.
    kb = pid % nk
    reverse = (bkh // 2) % 2
    kb = kb + reverse * (nk - 1 - 2 * kb)
    b = bkh // H_kv
    hkv = bkh % H_kv
    cols = kb * BN + tl.arange(0, BN)
    d = tl.arange(0, D)
    kv_stride = H_kv * D
    kv_base = (b * S * H_kv + hkv) * D
    kv_off = cols[:, None] * kv_stride + kv_base + d[None, :]
    k_tile = tl.load(k_ptr + kv_off)
    v_tile = tl.load(v_ptr + kv_off)
    dk_acc = tl.zeros((BN, D), tl.float32)
    dv_acc = tl.zeros((BN, D), tl.float32)
    nq = S // BM
    q_start = (kb * BN) // BM if IS_CAUSAL else 0
    nq_eff = nq - q_start
    total = GROUP * nq_eff
    q_stride = H * D
    for it in tl.range(0, total):
        g = it // nq_eff
        qb = q_start + it % nq_eff
        h = hkv * GROUP + g
        bh = b * H + h
        rows = qb * BM + tl.arange(0, BM)
        q_off = rows[:, None] * q_stride + (b * S * H + h) * D + d[None, :]
        q_tile = tl.load(q_ptr + q_off)
        do_tile = tl.load(do_ptr + q_off)
        lse = tl.load(lse_ptr + bh * S + rows)
        delta = tl.load(delta_ptr + bh * S + rows)
        s = tl.dot(q_tile, tl.trans(k_tile)) * SCALE
        if IS_CAUSAL:
            s = tl.where(cols[None, :] <= rows[:, None], s, -float("inf"))
        p = tl.exp(s - lse[:, None])
        dp = tl.dot(do_tile, tl.trans(v_tile))
        ds = p * (dp - delta[:, None]) * SCALE
        ds_tile = ds.to(q_tile.dtype)
        if ds_ptr is not None:
            block = bh * (nq * (nq + 1) // 2) + qb * (qb + 1) // 2 + kb
            ds_off = tl.arange(0, BM)[:, None] * BN + tl.arange(0, BN)[None, :]
            tl.store(ds_ptr + block * (BM * BN) + ds_off, ds_tile)
        # Manifest-only experiment: FP16 has a smaller finite range than BF16.
        # Round FP32 dS directly to FP16 for dK. Retain BF16 dS for dQ.
        if USE_HALF_DK:
            q_half = q_tile.to(tl.float32).to(tl.float16)
            dk_acc += tl.dot(tl.trans(ds.to(tl.float16)), q_half)
        else:
            dk_acc += tl.dot(tl.trans(ds_tile), q_tile)
        dv_acc += tl.dot(tl.trans(p.to(q_tile.dtype)), do_tile)
    tl.store(dk_ptr + kv_off, dk_acc)
    tl.store(dv_ptr + kv_off, dv_acc)


class _OpenTileOp:
    def __init__(self, *, target=None):
        if target not in (None, "opentile", "opentile_ascend"):
            raise ValueError("Only the OpenTile Ascend target is supported")

    def __call__(self, *args, **kwargs):
        if triton.runtime.driver.active.get_current_target().backend != "opentile_ascend":
            raise RuntimeError("Expected TRITON_BACKEND=opentile on Ascend")
        devices = {t.device for t in (*args, *kwargs.values()) if isinstance(t, torch.Tensor)}
        if devices != {torch.device("npu", torch.npu.current_device())}:
            raise ValueError("Inputs and output must be on the current NPU")
        return self.forward(*args, **kwargs)


class GQADenseBwdOp(_OpenTileOp):
    def __init__(self, is_causal=False, window_size_left=-1, window_size_right=-1,
                 sm_scale=None, softcap=None, *, target=None):
        super().__init__(target=target)
        self.config = (is_causal, window_size_left, window_size_right, sm_scale, softcap)

    def forward(self, do, q, k, v, o, lse):
        causal, left, right, sm_scale, softcap = self.config
        B, S, H, D = q.shape
        H_kv = k.shape[2]
        if not causal or left != -1 or right != -1 or softcap or S % 128 or D != 128:
            raise ValueError("Expected aligned Dense causal GQA with no window or softcap")
        group = H // H_kv
        scale = sm_scale or D ** -0.5
        nq = S // 128
        blocks = B * H * (nq * (nq + 1) // 2)
        if blocks * 128 * 128 * q.element_size() > 512 * 1024**2:
            raise ValueError("Triangle workspace exceeds 512 MiB")
        q, k, v, do, o, lse = (x.contiguous() for x in (q, k, v, do, o, lse))
        delta = torch.empty((B, H, S), dtype=torch.float32, device=q.device)
        ds = torch.empty((blocks, 128, 128), dtype=q.dtype, device=q.device)
        dq, dk, dv = (torch.empty_like(x) for x in (q, k, v))
        _delta_fast_kernel[(B * H * nq,)](do, o, delta, S, H, D, 128, num_warps=4)
        _dkdv_fast_kernel[(B * H_kv * nq,)](q, k, v, do, lse, delta, dk, dv, S, H, H_kv,
                                           D, 128, 128, group, scale, causal,
                                           q.dtype == torch.bfloat16 and group > 1, ds, num_warps=4)
        _dq_from_ds_kernel[(B * H * nq,)](ds, k, dq, S, H, H_kv, D, 128, group, num_warps=4)
        return dq, dk, dv
