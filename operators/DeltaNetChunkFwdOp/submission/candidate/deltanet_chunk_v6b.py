"""Ascend 950 DeltaNet chunk prep for C=DK=DV=64, v6b: v6's prep6 with half-row staging.

v6's ``_prep6`` loads k, v and beta as *full* tiles into each AIV (both AIVs load the whole
tile and each runs the full beta* VF / nd2nz / UB->L1 copy).  v6b stages each AIV's half
rows (sid-indexed load, M-split 2:1 ``dual_copy`` to L1) and otherwise reuses v6 verbatim:
same ``_walk6`` (CVGQA_DN_SPLITV) and the O4 with half-row staging (``_o4w2``).

Bit-identical to v6: same products, same operands, same K order; only the per-AIV staging
extent changes.  Env gate ``TILEOPS_DELTANET_V6B=1`` (default off, package does not import).
"""

import functools
import os
from typing import ClassVar

import tilelang
import tilelang.ascend.language as T
import torch

from tileops.backend import register_kernel_type
from tileops.kernels.ascend.linear_attention.deltanet_chunk_v6 import (
    _THREADS,
    _split_v,
    _walk6,
)
from tileops.kernels.ascend.linear_attention.deltanet_chunk_v6w2 import _o4w2
from tileops.kernels.kernel_base import Kernel
from tileops.kernels.linear_attention.call_spec import (
    DeltaNetChunkCall,
    DeltaNetChunkFwdInterface,
)

__all__ = ["AscendDeltaNetChunkV6bKernel"]


def _enabled_b() -> bool:
    """Whether the half-staged v6 prep serves (``TILEOPS_DELTANET_V6B=1``)."""
    return os.environ.get("TILEOPS_DELTANET_V6B", "0") in ("1", "true", "True")


@functools.lru_cache(maxsize=32)
def _prep6b(heads: int, num_chunks: int, c: int, dk: int, dv: int, dtype: str):
    """``_prep6`` with half-row staging (bit-identical): v6's prep6+

    Original docstring: ``_prep4`` with ``w`` and ``u`` fused into a single product: 13 -> 12 Cube products.

    Both right operands are multiplied by the same ``A_inv``, so concatenating them along N
    turns two (c,dk,64) and (c,dv,64) products into one (c, dk+dv, 64)::

        [w | u] = A_inv (64x64) @ [beta k | beta v]   (64 x 128)

    Measured product cost (``probe_w4_dn_gemm_cost.py``, card 0, 2048 blocks): a (64,64,64)
    product is 2.089 us per core and a (128,64,64) one is 3.171 us -- 1.52x, i.e. well under
    the 2.00x of two separate products, because the cost is the hand-off chain rather than the
    arithmetic.  The fused pair here is (c, dk+dv, c), a wider N with the same K.

    Difference from ``_prep4``::
      * one (c, dk+dv) fp32 tile carries ``[beta k | beta v]`` through UB -> L1 -> L0B;
      * one (c, dk+dv) fp32 L0C accumulator, drained once;
      * ``w`` and ``u`` are published from the two column halves of that single drain.

    Everything else -- the Gram, the Neumann doubling and the fp32 exactness -- is verbatim
    ``_prep4``, so ``A_inv`` is bit-identical and only ``w``/``u`` change rounding path.

    A taller-*M* fusion (stacking the doubling's two products, which share their right operand)
    would save more but is **not expressible**: ``T.dual_copy`` from a (c,c) UB tile to a
    (2c,c) L1 tile fails with ``ScalarDcacheBypass: vector-valued buffer store not implemented``,
    and there is no other way to build the stacked operand (UB -> L0 directly is rejected).
    """
    blocks = heads * num_chunks
    rounds = (c - 1).bit_length() - 1
    half = c // 2
    wide = dk + dv

    @T.prim_func
    def main(
        k: T.Tensor((blocks * c, dk), dtype),
        v: T.Tensor((blocks * c, dv), dtype),
        beta: T.Tensor((blocks * c,), dtype),
        Aw: T.Tensor((blocks * c, c), dtype),
        Au: T.Tensor((blocks * c, c), dtype),
        w: T.Tensor((blocks * c, dk), dtype),
        u: T.Tensor((blocks * c, dv), dtype),
        w32: T.Tensor((blocks * c, dk), "float32"),
        u32: T.Tensor((blocks * c, dv), "float32"),
    ):
        with T.MixedKernel(blocks, sids=2) as (bx, sid):
            base = bx * c

            k_st = T.alloc_shared((half, dk), dtype)
            v_st = T.alloc_shared((half, dv), dtype)
            b_st = T.alloc_shared((half,), dtype)
            f1 = T.alloc_shared((half, c), "float32")
            bur = T.alloc_shared((half, wide), "float32")
            npow = T.alloc_shared((half, c), "float32")
            ainv = T.alloc_shared((half, c), "float32")
            dr = T.alloc_shared((half, c), "float32")
            dw = T.alloc_shared((half, wide), "float32")
            a16 = T.alloc_shared((half, c), dtype)
            w16 = T.alloc_shared((half, dk), dtype)
            u16 = T.alloc_shared((half, dv), dtype)

            k_l1 = T.alloc_l1((c, dk), "float32")
            bk_l1 = T.alloc_l1((c, dk), "float32")
            ainv_l1 = T.alloc_l1((c, c), "float32")
            n_l1 = T.alloc_l1((c, c), "float32")
            bur_l1 = T.alloc_l1((c, wide), "float32")
            a_l0 = T.alloc_l0a((c, c), "float32")
            nt_l0 = T.alloc_l0b((c, c), "float32")
            nn_l0 = T.alloc_l0b((c, c), "float32")
            bu_l0 = T.alloc_l0b((c, wide), "float32")
            acc = T.alloc_l0c((c, c), "float32")
            accw = T.alloc_l0c((c, wide), "float32")

            T.annotate_buffer_versions(
                {k_st: 1, v_st: 1, b_st: 1, f1: 1, bur: 1, npow: 1, ainv: 1, dr: 1,
                 dw: 1, a16: 1, w16: 1, u16: 1, k_l1: 1, bk_l1: 1, ainv_l1: 1, n_l1: 1,
                 bur_l1: 1, a_l0: 1, nt_l0: 1, nn_l0: 1, bu_l0: 1, acc: 1, accw: 1}
            )

            T.copy(k[base + sid * half : base + sid * half + half, 0:dk], k_st)
            T.copy(v[base + sid * half : base + sid * half + half, 0:dv], v_st)
            T.copy(beta[base + sid * half : base + sid * half + half], b_st)

            with T.SimtVF(threads=_THREADS):
                for i, d in T.Parallel(half, dk):
                    f1[i, d] = T.cast(k_st[i, d], "float32")
            T.dual_copy(f1, k_l1)
            with T.SimtVF(threads=_THREADS):
                for i, d in T.Parallel(half, dk):
                    f1[i, d] = T.cast(k_st[i, d], "float32") * T.cast(b_st[i], "float32")
                    bur[i, d] = f1[i, d]
            T.dual_copy(f1, bk_l1)
            with T.SimtVF(threads=_THREADS):
                for i, d in T.Parallel(half, dv):
                    bur[i, dk + d] = T.cast(v_st[i, d], "float32") * T.cast(b_st[i], "float32")
            T.dual_copy(bur, bur_l1)

            # N = tril(beta k k^T, -1), then the first factor (I - N).
            T.copy(bk_l1, a_l0)
            T.copy(k_l1, nt_l0)
            T.gemm(a_l0, nt_l0, acc, transpose_B=True, clear_accum=True)
            T.dual_copy(acc, dr)
            with T.SimtVF(threads=_THREADS):
                for i, j in T.Parallel(half, c):
                    row = sid * half + i
                    nv = T.if_then_else(j < row, dr[i, j], 0.0)
                    npow[i, j] = nv
                    ainv[i, j] = T.if_then_else(row == j, 1.0, 0.0) - nv

            for _ in range(rounds):
                T.dual_copy(npow, n_l1)
                T.copy(n_l1, a_l0)
                T.copy(n_l1, nn_l0)
                T.gemm(a_l0, nn_l0, acc, transpose_B=False, clear_accum=True)
                T.dual_copy(acc, dr)
                with T.SimtVF(threads=_THREADS):
                    for i, j in T.Parallel(half, c):
                        npow[i, j] = dr[i, j]
                T.dual_copy(ainv, ainv_l1)
                T.copy(ainv_l1, a_l0)
                T.dual_copy(npow, n_l1)
                T.copy(n_l1, nn_l0)
                T.gemm(a_l0, nn_l0, acc, transpose_B=False, clear_accum=True)
                T.dual_copy(acc, dr)
                with T.SimtVF(threads=_THREADS):
                    for i, j in T.Parallel(half, c):
                        ainv[i, j] = ainv[i, j] + dr[i, j]

            with T.SimtVF(threads=_THREADS):
                for i, j in T.Parallel(half, c):
                    a16[i, j] = T.cast(ainv[i, j], dtype)
            T.dual_copy(a16, Aw[base : base + c, 0:c])
            T.dual_copy(a16, Au[base : base + c, 0:c])

            # [w | u] = A_inv @ [beta k | beta v]  -- one product instead of two.
            T.dual_copy(ainv, ainv_l1)
            T.copy(ainv_l1, a_l0)
            T.copy(bur_l1, bu_l0)
            T.gemm(a_l0, bu_l0, accw, transpose_B=False, clear_accum=True)
            T.dual_copy(accw, dw)
            with T.SimtVF(threads=_THREADS):
                for i, d in T.Parallel(half, dk):
                    w16[i, d] = T.cast(dw[i, d], dtype)
            T.dual_copy(w16, w[base : base + c, 0:dk])
            T.dual_copy(dw[0:half, 0:dk], w32[base : base + c, 0:dk])
            with T.SimtVF(threads=_THREADS):
                for i, d in T.Parallel(half, dv):
                    u16[i, d] = T.cast(dw[i, dk + d], dtype)
            T.dual_copy(u16, u[base : base + c, 0:dv])
            T.dual_copy(dw[0:half, dk:wide], u32[base : base + c, 0:dv])

    return tilelang.compile(main, target="ascend", out_idx=[3, 4, 5, 6, 7, 8])




class AscendDeltaNetChunkV6bKernel(Kernel, DeltaNetChunkFwdInterface):
    """v6 (C=DK=DV=64) with half-row staging in prep and o4 (bit-identical)."""

    devices: ClassVar[frozenset[str]] = frozenset({"npu"})
    preferred_over: ClassVar[frozenset[str]] = frozenset(
        {"ascend", "ascend-v2", "ascend-v4", "ascend-v6"}
    )

    @classmethod
    def refusal(cls, call: DeltaNetChunkCall) -> str | None:
        if not _enabled_b():
            return "TILEOPS_DELTANET_V6B is off; v6/v4/v2/v1 serves"
        if call.seq_len % call.chunk_size:
            return f"requires seq_len divisible by chunk_size, got {call.seq_len}"
        if call.chunk_size != 64 or call.dim_k != 64 or call.dim_v != 64:
            return (
                "v6b is budgeted for C=DK=DV=64, got chunk_size="
                f"{call.chunk_size}, dim_k={call.dim_k}, dim_v={call.dim_v}"
            )
        splits = _split_v()
        if splits < 1 or call.dim_v % splits or (call.dim_v // splits) % 16:
            return (
                f"CVGQA_DN_SPLITV={splits!r} cannot split dim_v={call.dim_v} into Cube-width "
                "V tiles (each must be a multiple of 16)"
            )
        return super().refusal(call)

    def __init__(self, call: DeltaNetChunkCall) -> None:
        reason = self.refusal(call)
        if reason is not None:
            raise ValueError(reason)
        super().__init__(device_index=call.device.index if call.device is not None else None)
        self.call = call
        self.dtype = call.dtype
        self._heads = call.batch * call.heads
        self._chunks = call.seq_len // call.chunk_size
        self._prep = _prep6b(
            self._heads, self._chunks, call.chunk_size, call.dim_k, call.dim_v, self.dtype_str
        )
        self._split_v = _split_v()
        self._walk = _walk6(
            self._heads, self._chunks, call.chunk_size, call.dim_k, call.dim_v,
            self.dtype_str, self._split_v,
        )
        self._o = _o4w2(
            self._heads, self._chunks, call.chunk_size, call.dim_k, call.dim_v,
            self.dtype_str,
        )

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        beta: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        self._require_devices(q=q, k=k, v=v, beta=beta)
        call = self.call
        flat = self._heads
        qk_shape = (flat, call.seq_len, call.dim_k)
        v_shape = (flat, call.seq_len, call.dim_v)
        k2 = k.reshape(qk_shape)
        q2 = q.reshape(qk_shape)
        v2 = v.reshape(v_shape)
        b2 = beta.reshape((flat, call.seq_len))

        Aw, Au, w, u, w32, u32 = self._prep(
            k2.reshape(-1, call.dim_k),
            v2.reshape(-1, call.dim_v),
            b2.reshape(-1),
        )
        S, vn = self._walk(
            k2.reshape(-1, call.dim_k),
            w32.reshape(-1, call.dim_k),
            u32.reshape(-1, call.dim_v),
        )
        S = S.view(flat, self._chunks + 1, call.dim_k, call.dim_v)
        o = self._o(q2, k2, vn.view(flat, call.seq_len, call.dim_v), S)
        head_shape = (call.batch, call.heads)
        return (
            o.view(*head_shape, call.seq_len, call.dim_v),
            S.view(*head_shape, self._chunks + 1, call.dim_k, call.dim_v),
            Aw.view(*head_shape, call.seq_len, call.chunk_size),
            Au.view(*head_shape, call.seq_len, call.chunk_size),
            w.view(*head_shape, call.seq_len, call.dim_k),
            u.view(*head_shape, call.seq_len, call.dim_v),
        )


register_kernel_type("DeltaNetChunkFwdOp", "ascend-v6b", AscendDeltaNetChunkV6bKernel)
