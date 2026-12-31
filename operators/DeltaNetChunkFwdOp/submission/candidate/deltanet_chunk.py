"""OpenTileIR/Triton implementation of DeltaNetChunkFwdOp (ungated chunked delta rule).

Two kernels:

* ``_prep_kernel`` — one program per 64-token chunk: Gram ``k k^T``, the unit
  lower-triangular matrix ``A = I + tril(beta * Gram, -1)``, its inverse
  ``A^{-1} = (I - N)(I + N^2)(I + N^4)(I + N^8)(I + N^16)(I + N^32)`` built by
  repeated squaring in fp16 (fp32 accumulators), and ``w = A^{-1}(beta k)``,
  ``u = A^{-1}(beta v)``.  Writes Aw, Au, w, u.
* ``_scan_kernel`` — one program per (head, value-column block): walks the chunks
  serially with an fp32 state ``h[DK, VB]`` and does the five per-chunk matmuls
  (``w h``, ``q k^T``, ``q h``, ``attn v_new``, ``k^T v_new``); writes o and the
  per-chunk state stack S (fp32, S[...,0] = 0).

Dots use fp16 operands and fp32 accumulation (bf16 inputs are promoted to the
fp16 prep chain, like the AscendNPU-IR v6d candidate; state stays fp32 and is
rounded only for the dot operands).  Shapes are multiples of 64, so no masks
other than the causal triangles are needed.
"""
import os

import torch
import triton
import triton.language as tl


def _vb_for(dv: int) -> int:
    """Value-column block for the scan kernel (env override for A/B)."""
    default = 32 if dv <= 64 else 64
    return int(os.environ.get("DNCHUNK_OT_VB", str(default)))


@triton.jit
def _prep_kernel(
    k_ptr, v_ptr, beta_ptr, aw_ptr, au_ptr, w_ptr, u_ptr,
    S, NLEV, BC: tl.constexpr, DK: tl.constexpr, DV: tl.constexpr,
):
    pid = tl.program_id(0)
    NC = S // BC
    bh = pid // NC
    c = pid % NC
    row0 = bh * S + c * BC
    rows = tl.arange(0, BC)
    dk = tl.arange(0, DK)
    dv = tl.arange(0, DV)

    k = tl.load(k_ptr + (row0 + rows)[:, None] * DK + dk[None, :])
    v = tl.load(v_ptr + (row0 + rows)[:, None] * DV + dv[None, :])
    beta = tl.load(beta_ptr + row0 + rows).to(tl.float32)

    k32 = k.to(tl.float32)
    k16 = k.to(tl.float16)
    gram = tl.dot(k16, tl.trans(k16))
    lower = rows[:, None] > rows[None, :]
    N = tl.where(lower, beta[:, None] * gram, 0.0)
    eye = tl.where(rows[:, None] == rows[None, :], 1.0, 0.0)
    P = eye - N
    Q = tl.dot(N.to(tl.float16), N.to(tl.float16))  # N^2
    # Runtime loop (5 levels = N^2..N^32): an unrolled 10-dot chain exceeds
    # OpenTileAS's cross-core event slot budget, so the loop keeps one copy.
    for _ in range(NLEV):
        P = P + tl.dot(P.to(tl.float16), Q.to(tl.float16))
        Q = tl.dot(Q.to(tl.float16), Q.to(tl.float16))

    kb = (k32 * beta[:, None]).to(tl.float16)
    vb = (v.to(tl.float32) * beta[:, None]).to(tl.float16)
    p16 = P.to(tl.float16)
    w = tl.dot(p16, kb)
    u = tl.dot(p16, vb)

    p_out = P.to(k.dtype)
    out_off = (row0 + rows)[:, None] * BC + rows[None, :]
    tl.store(aw_ptr + out_off, p_out)
    tl.store(au_ptr + out_off, p_out)
    tl.store(w_ptr + (row0 + rows)[:, None] * DK + dk[None, :], w.to(k.dtype))
    tl.store(u_ptr + (row0 + rows)[:, None] * DV + dv[None, :], u.to(k.dtype))


@triton.jit
def _scan_kernel(
    q_ptr, k_ptr, w_ptr, u_ptr, o_ptr, s_ptr,
    S, BC: tl.constexpr, DK: tl.constexpr, DV: tl.constexpr, VB: tl.constexpr,
):
    pid = tl.program_id(0)
    NV: tl.constexpr = DV // VB
    NC = S // BC
    vb = pid % NV
    bh = pid // NV

    rows = tl.arange(0, BC)
    dk = tl.arange(0, DK)
    dvv = tl.arange(0, VB)
    iv = vb * VB + dvv

    s_base = bh.to(tl.int64) * (NC + 1) * DK * DV
    h_off = dk[:, None] * DV + iv[None, :]
    h = tl.zeros((DK, VB), tl.float32)
    tl.store(s_ptr + s_base + h_off, h)

    # The state is carried through S itself (load S[...,c], store S[...,c+1]).
    # A register-resident loop-carried h fed back into the dots is miscompiled
    # by OpenTileAS's pipeline (wrong from chunk 1; num_stages=1 does not help),
    # while the memory round trip is correct (verified).
    for c in range(NC):
        row0 = bh * S + c * BC
        q = tl.load(q_ptr + (row0 + rows)[:, None] * DK + dk[None, :])
        k = tl.load(k_ptr + (row0 + rows)[:, None] * DK + dk[None, :])
        w = tl.load(w_ptr + (row0 + rows)[:, None] * DK + dk[None, :])
        u = tl.load(u_ptr + (row0 + rows)[:, None] * DV + iv[None, :])
        h = tl.load(s_ptr + s_base + c * DK * DV + h_off)

        q16 = q.to(tl.float16)
        k16 = k.to(tl.float16)
        h16 = h.to(tl.float16)
        v_new = u.to(tl.float32) - tl.dot(w.to(tl.float16), h16)
        vn16 = v_new.to(tl.float16)
        attn = tl.dot(q16, tl.trans(k16))
        attn = tl.where(rows[:, None] >= rows[None, :], attn, 0.0)
        o = tl.dot(q16, h16) + tl.dot(attn.to(tl.float16), vn16)
        tl.store(o_ptr + (row0 + rows)[:, None] * DV + iv[None, :], o.to(q.dtype))

        h = h + tl.dot(tl.trans(k16), vn16)
        tl.store(s_ptr + s_base + (c + 1) * DK * DV + h_off, h)


def deltanet_chunk(q, k, v, beta, chunk_size=64):
    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()
    beta = beta.contiguous()
    B, H, S, DK = q.shape
    DV = v.shape[-1]
    BC = int(chunk_size)
    NC = S // BC
    o = torch.empty((B, H, S, DV), dtype=q.dtype, device=q.device)
    state = torch.empty((B, H, NC + 1, DK, DV), dtype=torch.float32, device=q.device)
    aw = torch.empty((B, H, S, BC), dtype=q.dtype, device=q.device)
    au = torch.empty((B, H, S, BC), dtype=q.dtype, device=q.device)
    w = torch.empty((B, H, S, DK), dtype=q.dtype, device=q.device)
    u = torch.empty((B, H, S, DV), dtype=q.dtype, device=q.device)

    _prep_kernel[(B * H * NC,)](
        k, v, beta, aw, au, w, u, S, 5, BC, DK, DV, num_warps=4,
    )
    VB = _vb_for(DV)
    _scan_kernel[(B * H * (DV // VB),)](
        q, k, w, u, o, state, S, BC, DK, DV, VB, num_warps=4,
    )
    return o, state, aw, au, w, u
