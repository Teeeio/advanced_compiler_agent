"""OpenTileIR/Triton NSA varlen sparse-attention forward (pilot).

Semantics follow ``workloads/attention/nsa.py::NSAFwdWorkload`` of the
official TileOps-ascend950 harness (manifest ``NSAVarlenFwdOp``):

* packed ``q [T_q, H, D]``, ``k/v [T_q, H_kv, D]`` (T = packed token count;
  ``offsets [N+1]`` marks the request boundaries and
  ``token_indices [T_q, 2]`` holds ``(sequence id, position in sequence)``);
* the top-k **selection is already done by the workload**: each
  ``(token, kv head)`` gets ``block_indices [T_q, H_kv, SEL]`` (block ids
  relative to its own sequence, ascending, ``T_q`` is the "none" sentinel)
  and ``block_counts [T_q, H_kv]`` (how many leading slots are valid);
* block ``s`` contributes the ``block_size`` keys at local positions
  ``block_indices[s] * block_size + j``, i.e. the global packed rows
  ``offsets[seq] + pos``;
* a key is visible when ``s < block_counts`` and, for causal attention,
  ``pos <= qpos`` (non-causal: ``pos < sequence length``); scores are
  ``q @ k^T * scale`` per query head (``G = H // H_kv`` query heads share one
  KV head), softmaxed in fp32 and combined with ``v``; a token that sees no
  key writes zeros;
* output is the single tensor ``o_slc [T_q, H, D]`` in the input dtype.

Implementation of this pilot: one program owns ``NT`` consecutive packed
tokens of one KV head (``grid = (T_q // NT) * H_kv``; the wrapper picks the
largest NT <= 8 that divides T_q, capped at 4 when D > 64 or SEL >= 8, so the
four official calls use 8 / 8 / 7 / 4).  The program unrolls the NT tokens
with ``tl.static_range`` (packing amortizes the ~3.4 us per-program fixed
cost; for 4x2k 1.107 ms -> 0.281 ms with NT=8).  Per token it loads a
``BM``-row window of its G query heads (``BM = max(16, next_pow2(G))``, the
cube dot minimum; all official calls have G = 16) and loops over its
``block_counts`` selected blocks with a runtime ``tl.range(0, count,
num_stages=2)``.  Each block is a contiguous ``[block_size, D]`` row slice at
a scalar offset, so K/V loads are affine row tiles.  Per block: ``tl.dot``
QK, causal/end mask with ``-1.0e30``, online softmax (fp32 running
max/denominator), ``p`` narrowed to the input dtype, ``tl.dot`` PV.  A row
with no visible key (empty selection or all-sentinel blocks) ends with zero
denominator and writes zeros.  SEL, block_size, D, scale, is_causal and NT
are constexpr; offsets and selection metadata stay dynamic.  For causal
tokens the packed index gives ``bos = t - qpos`` (because token_indices is a
prefix layout), so the offsets load is only needed in the non-causal case.

OpenTileAS 3.6.0 codegen findings reproduced while bringing this up
(``work/newrepo-submission/scratch-ot-nsa/`` in the pilot workspace):

1. Flattening all ``SEL * BS`` selected slots into one tile and gathering
   K/V row by row (``block_indices[s] * BS + j``) is correct but lowered to
   element-wise scalar GM loads: 4x2k took 49.4 ms (about 350x the
   AscendNPU-IR kernel).  Loading one contiguous block tile per loop
   iteration avoids it.
2. Loading ``block_indices`` as a **scalar** and using it as the base of an
   affine ``[BS, D]`` tile load is only correct inside a runtime
   ``tl.range(..., num_stages=2)`` loop.  Straight-line code or an unrolled
   ``static_range`` either aborts AICORE (``rtStreamSynchronize 0x7bc87``)
   when the address carries a clamp, or silently computes wrong rows;
   removing the inner block loop and pipelining tokens instead (a 0.207 ms
   SEL=1 specialisation) is also wrong.  This kernel therefore keeps the
   runtime per-block loop even for SEL=1.
3. The same kernel profiled at 4x2k before packing: AIC scalar 78.6% of AIC
   time (997.7 us of 1268.7 us), MAC 3.7%, AIV vec 12.3% of AIV time.  The
   per-token fixed cost (~3.4 us; IR ~0.47 us) is what packing addresses;
   the block loop adds only ~0.2 us per extra selected block.  NT=16/32 are
   much slower (2.0/2.1 ms) because the unrolled body outgrows the
   instruction/register budget, and a nested runtime outer token loop is
   correct but slower (0.329 ms).

Accuracy: the reference narrows neither the probabilities nor the gather,
but the official tolerance (``Exact``: fp16 1e-3, bf16 1.6e-2) was set for
tensor-core implementations that narrow unnormalized weights before P @ V
(see ``NSAFwdWorkload.verification``); this pilot follows the same path as
the AscendNPU-IR kernels and matches their max_abs_err on all four cases.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _nsa_varlen_kernel(
    q_ptr, k_ptr, v_ptr, bi_ptr, bc_ptr, off_ptr, ti_ptr, o_ptr,
    H: tl.constexpr, H_KV: tl.constexpr, G: tl.constexpr, D: tl.constexpr,
    BS: tl.constexpr, SEL: tl.constexpr, BM: tl.constexpr,
    SCALE: tl.constexpr, IS_CAUSAL: tl.constexpr,
    STAGES: tl.constexpr, NT: tl.constexpr,
):
    pid = tl.program_id(0)
    hkv = pid % H_KV
    t0 = (pid // H_KV) * NT

    r = tl.arange(0, BM)
    d = tl.arange(0, D)
    # BM-row affine window of query heads (dot needs >= 16 rows); the G rows
    # owned by this KV head are row_off .. row_off + G - 1.
    base = tl.minimum(hkv * G, H - BM)
    row_off = hkv * G - base
    rows_owned = (r >= row_off) & (r < row_off + G)
    lane = tl.arange(0, BS)

    for i in tl.static_range(0, NT):
        t = t0 + i
        # token_indices[t] = (sequence id, position in the sequence).
        # Causal tokens need only the local position: the packed index is
        # bos + qpos == t, so bos = t - qpos and no offsets load is needed.
        # The non-causal mask needs the sequence end, hence the offsets load.
        qpos = tl.load(ti_ptr + 2 * t + 1)
        if IS_CAUSAL:
            bos = t - qpos
        else:
            seq = tl.load(ti_ptr + 2 * t)
            bos = tl.load(off_ptr + seq)
            eos = tl.load(off_ptr + seq + 1)
            n_token = eos - bos
        count = tl.load(bc_ptr + t * H_KV + hkv)

        q = tl.load(q_ptr + t * (H * D) + (base + r)[:, None] * D + d[None, :])

        m = tl.full((BM,), -1.0e30, tl.float32)
        l = tl.zeros((BM,), tl.float32)
        acc = tl.zeros((BM, D), tl.float32)

        # NOTE: this must stay a runtime tl.range loop (see module docstring).
        for s in tl.range(0, count, num_stages=STAGES):
            bidx = tl.load(bi_ptr + t * (H_KV * SEL) + hkv * SEL + s)
            pos = bidx * BS + lane
            if IS_CAUSAL:
                vis = pos <= qpos
            else:
                vis = pos < n_token
            # The mask above makes every out-of-sequence row invisible, so
            # the address needs no clamp (a clamp would make it non-affine).
            k_off = (bos + pos)[:, None] * (H_KV * D) + hkv * D + d[None, :]
            k = tl.load(k_ptr + k_off, mask=vis[:, None], other=0.0)
            sc = tl.dot(q, tl.trans(k)) * SCALE
            sc = tl.where(vis[None, :], sc, -1.0e30)

            m_new = tl.maximum(m, tl.max(sc, axis=1))
            m_safe = tl.where(m_new > -1.0e29, m_new, 0.0)
            alpha = tl.exp(m - m_safe)
            p = tl.exp(sc - m_safe[:, None])
            l = l * alpha + tl.sum(p, axis=1)

            v = tl.load(v_ptr + k_off, mask=vis[:, None], other=0.0)
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
            m = m_new

        o = (acc / tl.where(l > 0.0, l, 1.0)[:, None]).to(q.dtype)
        tl.store(
            o_ptr + t * (H * D) + (base + r)[:, None] * D + d[None, :],
            o,
            mask=rows_owned[:, None],
        )


def _pick_nt(T, D, SEL, nt):
    if nt is not None:
        nt = int(nt)
        if nt < 1 or T % nt:
            raise ValueError(f"NSAVarlenFwdOp pilot: NT={nt} must divide T={T}")
        return nt
    limit = 4 if (D > 64 or SEL >= 8) else 8
    for candidate in range(min(limit, T), 0, -1):
        if T % candidate == 0:
            return candidate
    return 1


def nsa_varlen(
    q, k, v, block_indices, block_counts, offsets, token_indices,
    *, is_causal=True, scale=None, block_size=32,
    num_warps=4, pipe_stages=2, nt=None,
):
    """Sparse NSA forward for the manifest calls (16-bit q/k/v, D <= 128)."""
    if q.dtype not in (torch.float16, torch.bfloat16):
        raise NotImplementedError(f"OpenTileIR NSA pilot: unsupported dtype {q.dtype}")
    assert k.dtype == v.dtype == q.dtype
    assert q.ndim == 3 and k.ndim == 3 and v.ndim == 3
    T, H, D = q.shape
    H_kv = k.shape[1]
    assert k.shape == (T, H_kv, D) and v.shape == k.shape
    assert block_indices.ndim == 3 and block_indices.shape[:2] == (T, H_kv)
    assert block_counts.shape == (T, H_kv)
    assert offsets.ndim == 1 and offsets.shape[0] >= 2
    assert token_indices.shape == (T, 2)
    assert H % H_kv == 0
    G = H // H_kv
    BS = int(block_size)
    SEL = int(block_indices.shape[-1])
    if BS < 16 or (BS & (BS - 1)) != 0:
        raise NotImplementedError(f"OpenTileIR NSA pilot: block_size must be a power of two >= 16, got {BS}")
    if SEL < 1:
        raise NotImplementedError(f"OpenTileIR NSA pilot: SEL must be positive, got {SEL}")
    if (D & (D - 1)) != 0 or D > 128:
        raise NotImplementedError(f"OpenTileIR NSA pilot: D must be a power of two <= 128, got {D}")
    if scale is None:
        scale = D ** -0.5
    BM = max(16, triton.next_power_of_2(G))
    assert H >= BM, "H must be at least the 16-row dot minimum"
    nt = _pick_nt(T, D, SEL, nt)

    out = torch.empty((T, H, D), dtype=q.dtype, device=q.device)
    grid = ((T // nt) * H_kv,)
    _nsa_varlen_kernel[grid](
        q, k, v, block_indices, block_counts, offsets, token_indices, out,
        H, H_kv, G, D, BS, SEL, BM,
        float(scale), bool(is_causal), int(pipe_stages), nt,
        num_warps=num_warps, multibuffer=False,
    )
    return out
