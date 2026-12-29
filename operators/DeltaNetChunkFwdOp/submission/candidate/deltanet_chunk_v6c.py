"""Ascend 950 DeltaNet chunk prep for C=DK=DV=64, v6c: v6b's prep with M-paired Neumann.

Numerically **bit-identical** to v6b (and v6): the same fp32 products with the same operands
and the same K=64 dot-product order; only

* the two Neumann products that share their right operand ``Npow`` are computed as one
  taller-M (128,64,64) Cube product instead of two (64,64,64) products, and
* the ``npow`` / ``ainv`` half-row tiles are folded into one ``nw`` (c,c) tile per AIV
  (top half = this AIV's Npow rows, bottom half = its A rows).

This is the exact same M-pairing that v6w2 applied to the wide (DK=DV=128) prep, back-ported
to the C=64 train path: the Neumann chain per chunk (B = right operand) is::

    sq0  N  -> N2        B=N
    upd1 A  <- A + A N2  B=N2       sq1  N2 -> N4    B=N2
    upd2 A  <- A + A N4  B=N4       sq2  N4 -> N8    B=N4
    upd3 A  <- A + A N8  B=N8       sq3  N8 -> N16   B=N8
    upd4 A  <- A + A N16 B=N16      sq4  N16-> N32   B=N16
    upd5 A  <- A + A N32 B=N32

Every ``upd_k`` and ``sq_k`` share B = N^{2^k}, so ``[A; Npow]`` (128 x 64) @ Npow turns
two (64,64,64) products into one (128,64,64) product.  Neumann 10 -> 6 products; prep is
Gram + 6 + [w|u] = 8 products instead of 12.

Budget (C=DK=DV=64)::

    L0A  ga_l0 (Gram A = beta*k, fp32) 16 + a_l0 (paired A, fp32) 32 + a_s (single A, fp32) 16 = 64
    L0B  gb_l0 (Gram B = k, fp32) 16 + nb_l0 (Npow B, fp32) 16 + bu_l0 (w/u B, fp32) 32 = 64
    L0C  accg (c,c) 16 + acc2 (2c,c) 32 + accw (c,wide) 32 = 80
    L1   k_l1 16 + bk_l1 16 + bur_l1 32 + ainv_l1 16 + n_l1 16 + an_l1 32 = 128
    UB   k_st+v_st 8, b_st 0.06, f1 8, bur 16, nw 16, drn 16, dr 8, dw 16, a16/w16/u16 12 = ~100

The fp32 Gram ``(beta*k) @ k^T`` is verbatim v6b's (bit-identical); only the Neumann
reordering changes the product *count*, not the arithmetic.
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

__all__ = ["AscendDeltaNetChunkV6cKernel"]


def _enabled_c() -> bool:
    """Whether the M-paired v6b prep serves (``TILEOPS_DELTANET_V6C=1``)."""
    return os.environ.get("TILEOPS_DELTANET_V6C", "0") in ("1", "true", "True")


@functools.lru_cache(maxsize=32)
def _prep6c(heads: int, num_chunks: int, c: int, dk: int, dv: int, dtype: str):
    """v6b's prep6 with M-paired Neumann (bit-identical): 12 -> 8 Cube products."""
    blocks = heads * num_chunks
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
            nw = T.alloc_shared((c, c), "float32")
            drn = T.alloc_shared((c, c), "float32")
            dr = T.alloc_shared((half, c), "float32")
            dw = T.alloc_shared((half, wide), "float32")
            a16 = T.alloc_shared((half, c), dtype)
            w16 = T.alloc_shared((half, dk), dtype)
            u16 = T.alloc_shared((half, dv), dtype)

            k_l1 = T.alloc_l1((c, dk), "float32")
            bk_l1 = T.alloc_l1((c, dk), "float32")
            bur_l1 = T.alloc_l1((c, wide), "float32")
            ainv_l1 = T.alloc_l1((c, c), "float32")
            n_l1 = T.alloc_l1((c, c), "float32")
            an_l1 = T.alloc_l1((2 * c, c), "float32")
            ga_l0 = T.alloc_l0a((c, dk), "float32")
            a_l0 = T.alloc_l0a((2 * c, c), "float32")
            a_s = T.alloc_l0a((c, c), "float32")
            gb_l0 = T.alloc_l0b((c, dk), "float32")
            nb_l0 = T.alloc_l0b((c, c), "float32")
            bu_l0 = T.alloc_l0b((c, wide), "float32")
            accg = T.alloc_l0c((c, c), "float32")
            acc2 = T.alloc_l0c((2 * c, c), "float32")
            accw = T.alloc_l0c((c, wide), "float32")

            T.annotate_buffer_versions(
                {k_st: 1, v_st: 1, b_st: 1, f1: 1, bur: 1, nw: 1, drn: 1, dr: 1, dw: 1,
                 a16: 1, w16: 1, u16: 1, k_l1: 1, bk_l1: 1, bur_l1: 1, ainv_l1: 1, n_l1: 1,
                 an_l1: 1, ga_l0: 1, a_l0: 1, a_s: 1, gb_l0: 1, nb_l0: 1, bu_l0: 1,
                 accg: 1, acc2: 1, accw: 1}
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

            # Gram = (beta k) @ k^T (fp32, bit-identical to v6b), then N = tril(., -1).
            T.copy(bk_l1, ga_l0)
            T.copy(k_l1, gb_l0)
            T.gemm(ga_l0, gb_l0, accg, transpose_B=True, clear_accum=True)
            T.dual_copy(accg, dr)
            with T.SimtVF(threads=_THREADS):
                for i, j in T.Parallel(half, c):
                    row = sid * half + i
                    nv = T.if_then_else(j < row, dr[i, j], 0.0)
                    nw[i, j] = nv
                    nw[half + i, j] = T.if_then_else(row == j, 1.0, 0.0) - nv

            # sq0: Npow2 = Npow Npow (single product).
            T.dual_copy(nw[0:half, 0:c], n_l1)
            T.copy(n_l1, a_s)
            T.copy(n_l1, nb_l0)
            T.gemm(a_s, nb_l0, accg, transpose_B=False, clear_accum=True)
            T.dual_copy(accg, dr)
            with T.SimtVF(threads=_THREADS):
                for i, j in T.Parallel(half, c):
                    nw[i, j] = dr[i, j]

            # 4 paired rounds: [Npow; A] @ Npow -> [Npow^2; A Npow].
            for _ in range(4):
                T.dual_copy(nw[0:half, 0:c], n_l1)
                T.dual_copy(nw, an_l1)
                T.copy(n_l1, nb_l0)
                T.copy(an_l1, a_l0)
                T.gemm(a_l0, nb_l0, acc2, transpose_B=False, clear_accum=True)
                T.dual_copy(acc2, drn)
                with T.SimtVF(threads=_THREADS):
                    for i, j in T.Parallel(half, c):
                        nw[i, j] = drn[i, j]
                    for i, j in T.Parallel(half, c):
                        nw[half + i, j] = nw[half + i, j] + drn[half + i, j]

            # upd5: A <- A + A Npow32 (single product).
            T.dual_copy(nw[half:c, 0:c], ainv_l1)
            T.dual_copy(nw[0:half, 0:c], n_l1)
            T.copy(ainv_l1, a_s)
            T.copy(n_l1, nb_l0)
            T.gemm(a_s, nb_l0, accg, transpose_B=False, clear_accum=True)
            T.dual_copy(accg, dr)
            with T.SimtVF(threads=_THREADS):
                for i, j in T.Parallel(half, c):
                    nw[half + i, j] = nw[half + i, j] + dr[i, j]

            # publish Aw/Au (bf16 A_inv).
            T.dual_copy(nw[half:c, 0:c], ainv_l1)
            with T.SimtVF(threads=_THREADS):
                for i, j in T.Parallel(half, c):
                    a16[i, j] = T.cast(nw[half + i, j], dtype)
            T.dual_copy(a16, Aw[base : base + c, 0:c])
            T.dual_copy(a16, Au[base : base + c, 0:c])

            # [w | u] = A_inv @ [beta k | beta v]  -- one product instead of two.
            T.copy(ainv_l1, a_s)
            T.copy(bur_l1, bu_l0)
            T.gemm(a_s, bu_l0, accw, transpose_B=False, clear_accum=True)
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


class AscendDeltaNetChunkV6cKernel(Kernel, DeltaNetChunkFwdInterface):
    """v6b (C=DK=DV=64) with M-paired Neumann prep (bit-identical)."""

    devices: ClassVar[frozenset[str]] = frozenset({"npu"})
    preferred_over: ClassVar[frozenset[str]] = frozenset(
        {"ascend", "ascend-v2", "ascend-v4", "ascend-v6", "ascend-v6b"}
    )

    @classmethod
    def refusal(cls, call: DeltaNetChunkCall) -> str | None:
        if not _enabled_c():
            return "TILEOPS_DELTANET_V6C is off; v6b/v6/v4/v2/v1 serves"
        if call.seq_len % call.chunk_size:
            return f"requires seq_len divisible by chunk_size, got {call.seq_len}"
        if call.chunk_size != 64 or call.dim_k != 64 or call.dim_v != 64:
            return (
                "v6c is budgeted for C=DK=DV=64, got chunk_size="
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
        self._prep = _prep6c(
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


register_kernel_type("DeltaNetChunkFwdOp", "ascend-v6c", AscendDeltaNetChunkV6cKernel)

# v6d (fp16 Neumann chain) is COW and not imported by the shared package init; load it
# only when its gate is on, so the default import closure and the existing routes stay
# byte-identical to the submitted package.
if os.environ.get("TILEOPS_DELTANET_V6D", "1") in ("1", "true", "True"):
    from tileops.kernels.ascend.linear_attention import deltanet_chunk_v6d  # noqa: F401
