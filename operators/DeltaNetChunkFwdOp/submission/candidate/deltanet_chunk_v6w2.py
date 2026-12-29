"""Ascend 950 wide (C=64, DK=DV=128) DeltaNet prep, v6w2: M-paired Neumann chain.

Numerically **bit-identical** to v6w's ``_prep_wide``: the same fp32 products with the same
operands and the same K=64 dot-product order; only

* two products that share their right operand are computed as one taller-M Cube product,
* the beta* staging / k,v loads are split half-per-AIV (v6w staged full tiles on both AIVs).

The Neumann chain per chunk (B = right operand)::

    sq0  N  -> N2        B=N
    upd1 A  <- A + A N2  B=N2       sq1  N2 -> N4    B=N2
    upd2 A  <- A + A N4  B=N4       sq2  N4 -> N8    B=N4
    upd3 A  <- A + A N8  B=N8       sq3  N8 -> N16   B=N8
    upd4 A  <- A + A N16 B=N16      sq4  N16-> N32   B=N16
    upd5 A  <- A + A N32 B=N32

Every ``upd_k`` and ``sq_k`` share B = N^{2^k}, so stacking their left operands
``[A; Npow]`` (128 x 64) turns two (64,64,64) products into one (128,64,64) product with the
identical per-element dot product.  The chain becomes 1 single (sq0) + 4 paired + 1 single
(upd5) = 6 products instead of 10; prep is 9 products (Gram + 6 + w + u) instead of 13.

Cross-AIV layout (why the old 12-04 "M 向堆叠不可表达" wall does not apply here): each AIV
keeps a (c,c) fp32 tile ``nw`` whose top half is its rows of Npow and bottom half its rows
of A.  ``T.dual_copy(nw, an_l1)`` (UB 64x64 -> L1 128x64, M-split 2:1) produces
``[Npow_top; A_top; Npow_bot; A_bot]``; the (128,64) L0C drain ``dual_copy(acc2, drn)``
hands AIV0 rows 0..63 = ``[Npow2_top; (A Npow)_top]`` and AIV1
``[Npow2_bot; (A Npow)_bot]`` -- exactly the next round's ``nw`` layout.  No cross-AIV move
and no GM exchange.

Budget (C=64, DK=DV=128; UB 248 KiB / 216 KiB launchable, L0A/L0B 64 KiB, L0C 256 KiB,
L1 512 KiB)::

    L0A  ga_l0 (Gram A, bf16) 16 + a_l0 (paired A, fp32) 32 + a_s (sq0/w/u A, fp32) 16 = 64
    L0B  gb_l0 (Gram B, bf16) 16 + nb_l0 (Npow B, fp32) 16 + bu_l0 (w/u B, fp32) 32 = 64
    L0C  accg (c,c) 16 + acc2 (2c,c) 32 + accw (c,dk) 32 = 80
    L1   k 16 + bk 32 + bv 32 + an_l1 32 + n_l1 16 + ainv_l1 16 = 144
    UB   k_st+v_st 16, fb 16, nw 16, drn 16, dr 8, dw 16, w16 8, ainv16 8 = ~120
"""

import functools
import os
from typing import ClassVar

import tilelang
import tilelang.ascend.language as T
import torch

from tileops.backend import register_kernel_type
from tileops.kernels.ascend.linear_attention.deltanet_chunk_v6 import _THREADS, _o4
from tileops.kernels.ascend.linear_attention.deltanet_chunk_v6w import (
    _WIDE_CHUNK,
    _WIDE_DIM,
    _check_wide,
    _splitv_wide,
    _walk_wide,
)
from tileops.kernels.kernel_base import Kernel
from tileops.kernels.linear_attention.call_spec import (
    DeltaNetChunkCall,
    DeltaNetChunkFwdInterface,
)

__all__ = ["AscendDeltaNetChunkV6w2Kernel"]


def _enabled2() -> bool:
    """Whether the M-paired wide preparation serves (``TILEOPS_DELTANET_V6W2=1``)."""
    return os.environ.get("TILEOPS_DELTANET_V6W2", "0") in ("1", "true", "True")


@functools.lru_cache(maxsize=32)
def _prep_wide2(heads: int, num_chunks: int, c: int, dk: int, dv: int, dtype: str):
    """v6w's wide preparation with M-paired Neumann + half-row staging."""
    blocks = heads * num_chunks
    half = c // 2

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

            # Only this AIV's half rows are staged: load, beta* VF and the UB->L1 staging
            # are per-AIV halves reunited via dual_copy (v6w staged full tiles on both AIVs).
            k_st = T.alloc_shared((half, dk), dtype)
            v_st = T.alloc_shared((half, dv), dtype)
            b_st = T.alloc_shared((half,), dtype)
            fb = T.alloc_shared((half, dk), "float32")
            # nw: rows 0..half-1 = this AIV's Npow rows, rows half..c-1 = its A rows.
            nw = T.alloc_shared((c, c), "float32")
            drn = T.alloc_shared((c, c), "float32")
            dr = T.alloc_shared((half, c), "float32")
            dw = T.alloc_shared((half, dk), "float32")
            w16 = T.alloc_shared((half, dk), dtype)
            ainv16 = T.alloc_shared((half, c), dtype)

            k_l1 = T.alloc_l1((c, dk), dtype)
            bk_l1 = T.alloc_l1((c, dk), "float32")
            bv_l1 = T.alloc_l1((c, dv), "float32")
            ainv_l1 = T.alloc_l1((c, c), "float32")
            n_l1 = T.alloc_l1((c, c), "float32")
            an_l1 = T.alloc_l1((2 * c, c), "float32")
            ga_l0 = T.alloc_l0a((c, dk), dtype)
            a_l0 = T.alloc_l0a((2 * c, c), "float32")
            a_s = T.alloc_l0a((c, c), "float32")
            gb_l0 = T.alloc_l0b((c, dk), dtype)
            nb_l0 = T.alloc_l0b((c, c), "float32")
            bu_l0 = T.alloc_l0b((c, dk), "float32")
            accg = T.alloc_l0c((c, c), "float32")
            acc2 = T.alloc_l0c((2 * c, c), "float32")
            accw = T.alloc_l0c((c, dk), "float32")

            T.annotate_buffer_versions(
                {k_st: 1, v_st: 1, b_st: 1, fb: 1, nw: 1, drn: 1, dr: 1, dw: 1,
                 w16: 1, ainv16: 1, k_l1: 1, bk_l1: 1, bv_l1: 1, ainv_l1: 1, n_l1: 1,
                 an_l1: 1, ga_l0: 1, a_l0: 1, a_s: 1, gb_l0: 1, nb_l0: 1, bu_l0: 1,
                 accg: 1, acc2: 1, accw: 1}
            )

            T.copy(k[base + sid * half : base + sid * half + half, 0:dk], k_st)
            T.copy(k[base : base + c, 0:dk], k_l1)
            T.copy(v[base + sid * half : base + sid * half + half, 0:dv], v_st)
            T.copy(beta[base + sid * half : base + sid * half + half], b_st)

            with T.SimtVF(threads=_THREADS):
                for i, d in T.Parallel(half, dk):
                    fb[i, d] = T.cast(k_st[i, d], "float32") * T.cast(b_st[i], "float32")
            T.dual_copy(fb, bk_l1)

            # Gram = k k^T (bf16), then N = tril(beta * Gram, -1) and A = I - N.
            T.copy(k_l1, ga_l0)
            T.copy(k_l1, gb_l0)
            T.gemm(ga_l0, gb_l0, accg, transpose_B=True, clear_accum=True)
            T.dual_copy(accg, dr)
            with T.SimtVF(threads=_THREADS):
                for i, j in T.Parallel(half, c):
                    row = sid * half + i
                    nv = dr[i, j] * T.cast(b_st[i], "float32")
                    nv = T.if_then_else(j < row, nv, 0.0)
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

            # 4 paired rounds: [A; Npow] @ Npow -> [A Npow; Npow^2].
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

            # publish Aw/Au (bf16 A_inv) and reload the final A_inv into L1.
            T.dual_copy(nw[half:c, 0:c], ainv_l1)
            with T.SimtVF(threads=_THREADS):
                for i, j in T.Parallel(half, c):
                    ainv16[i, j] = T.cast(nw[half + i, j], dtype)
            T.dual_copy(ainv16, Aw[base : base + c, 0:c])
            T.dual_copy(ainv16, Au[base : base + c, 0:c])

            # beta*v staged late into the shared fp32 tile (after the beta*k reader retired).
            with T.SimtVF(threads=_THREADS):
                for i, d in T.Parallel(half, dv):
                    fb[i, d] = T.cast(v_st[i, d], "float32") * T.cast(b_st[i], "float32")
            T.dual_copy(fb, bv_l1)

            # w = A_inv (beta k), u = A_inv (beta v)
            T.copy(ainv_l1, a_s)
            T.copy(bk_l1, bu_l0)
            T.gemm(a_s, bu_l0, accw, transpose_B=False, clear_accum=True)
            T.dual_copy(accw, dw)
            with T.SimtVF(threads=_THREADS):
                for i, d in T.Parallel(half, dk):
                    w16[i, d] = T.cast(dw[i, d], dtype)
            T.dual_copy(w16, w[base : base + c, 0:dk])
            T.dual_copy(dw, w32[base : base + c, 0:dk])

            T.copy(bv_l1, bu_l0)
            T.gemm(a_s, bu_l0, accw, transpose_B=False, clear_accum=True)
            T.dual_copy(accw, dw)
            with T.SimtVF(threads=_THREADS):
                for i, d in T.Parallel(half, dv):
                    w16[i, d] = T.cast(dw[i, d], dtype)
            T.dual_copy(w16, u[base : base + c, 0:dv])
            T.dual_copy(dw, u32[base : base + c, 0:dv])

    return tilelang.compile(main, target="ascend", out_idx=[3, 4, 5, 6, 7, 8])


@functools.lru_cache(maxsize=32)
def _o4w2(heads: int, num_chunks: int, c: int, dk: int, dv: int, dtype: str):
    """v6's ``_o4`` with half-row staging (bit-identical).

    v6's ``_o4`` copies q, k and S as *full* tiles into each AIV's UB (both AIVs load the
    whole 64 KB S state, 128 KB per block).  Here every staging tile is this AIV's half:
    q/k (32,dk), S (64,dv), and the three full L1 tiles are rebuilt with M-split dual_copy.
    """
    half_c = c // 2
    half_k = dk // 2
    total = num_chunks * c

    @T.prim_func
    def main(
        q: T.Tensor((heads, total, dk), dtype),
        k: T.Tensor((heads, total, dk), dtype),
        vn: T.Tensor((heads, total, dv), dtype),
        S: T.Tensor((heads, num_chunks + 1, dk, dv), "float32"),
        o: T.Tensor((heads, total, dv), dtype),
    ):
        with T.MixedKernel(heads * num_chunks, sids=2) as (bx, sid):
            head = bx // num_chunks
            row = (bx % num_chunks) * c

            q_st = T.alloc_shared((half_c, dk), dtype)
            k_st = T.alloc_shared((half_c, dk), dtype)
            h32 = T.alloc_shared((half_k, dv), "float32")
            h16 = T.alloc_shared((half_k, dv), dtype)
            sc = T.alloc_shared((half_c, c), "float32")
            sc16 = T.alloc_shared((half_c, c), dtype)
            o32 = T.alloc_shared((half_c, dv), "float32")
            o16 = T.alloc_shared((half_c, dv), dtype)

            q_l1 = T.alloc_l1((c, dk), dtype)
            k_l1 = T.alloc_l1((c, dk), dtype)
            h_l1 = T.alloc_l1((dk, dv), dtype)
            at_l1 = T.alloc_l1((c, c), dtype)
            vn_l1 = T.alloc_l1((c, dv), dtype)

            q_l0 = T.alloc_l0a((c, dk), dtype)
            k_l0 = T.alloc_l0b((c, dk), dtype)
            h_l0 = T.alloc_l0b((dk, dv), dtype)
            at_l0 = T.alloc_l0a((c, c), dtype)
            vn_l0 = T.alloc_l0b((c, dv), dtype)
            sc_l0c = T.alloc_l0c((c, c), "float32")
            ac_l0c = T.alloc_l0c((c, dv), "float32")

            T.annotate_buffer_versions(
                {q_st: 1, k_st: 1, h32: 1, h16: 1, sc: 1, sc16: 1, o32: 1, o16: 1,
                 q_l1: 1, k_l1: 1, h_l1: 1, at_l1: 1, vn_l1: 1,
                 q_l0: 1, k_l0: 1, h_l0: 1, at_l0: 1, vn_l0: 1, sc_l0c: 1, ac_l0c: 1}
            )

            T.copy(q[head, row + sid * half_c : row + sid * half_c + half_c, 0:dk], q_st)
            T.copy(k[head, row + sid * half_c : row + sid * half_c + half_c, 0:dk], k_st)
            T.copy(
                S[head, bx % num_chunks, sid * half_k : sid * half_k + half_k, 0:dv],
                h32,
            )
            T.dual_copy(q_st, q_l1)
            T.dual_copy(k_st, k_l1)
            with T.SimtVF(threads=_THREADS):
                for i, j in T.Parallel(half_k, dv):
                    h16[i, j] = T.cast(h32[i, j], dtype)
            T.dual_copy(h16, h_l1)
            T.copy(vn[head, row : row + c, 0:dv], vn_l1)

            T.copy(q_l1, q_l0)
            T.copy(k_l1, k_l0)
            T.copy(h_l1, h_l0)
            T.copy(at_l1, at_l0)
            T.copy(vn_l1, vn_l0)

            # attn = tril(q k^T), inclusive diagonal.
            T.gemm(q_l0, k_l0, sc_l0c, transpose_B=True, clear_accum=True)
            T.dual_copy(sc_l0c, sc)
            with T.SimtVF(threads=_THREADS):
                for i, j in T.Parallel(half_c, c):
                    gi = sid * half_c + i
                    sc16[i, j] = T.cast(T.if_then_else(j <= gi, sc[i, j], 0.0), dtype)
            T.dual_copy(sc16, at_l1)
            T.copy(at_l1, at_l0)

            # o = q h_prev + attn v_new, one fp32 L0C tile, one drain.
            T.gemm(q_l0, h_l0, ac_l0c, transpose_B=False, clear_accum=True)
            T.gemm(at_l0, vn_l0, ac_l0c, transpose_B=False, clear_accum=False)
            T.dual_copy(ac_l0c, o32)
            with T.SimtVF(threads=_THREADS):
                for i, j in T.Parallel(half_c, dv):
                    o16[i, j] = T.cast(o32[i, j], dtype)
            T.dual_copy(o16, o[head, row : row + c, 0:dv])

    return tilelang.compile(main, target="ascend", out_idx=[4])


class AscendDeltaNetChunkV6w2Kernel(Kernel, DeltaNetChunkFwdInterface):
    """v6w with the Neumann chain M-paired + half-row staging (bit-identical)."""

    devices: ClassVar[frozenset[str]] = frozenset({"npu"})
    preferred_over: ClassVar[frozenset[str]] = frozenset(
        {"ascend", "ascend-v2", "ascend-v4", "ascend-v6", "ascend-v6w"}
    )

    @classmethod
    def refusal(cls, call: DeltaNetChunkCall) -> str | None:
        if not _enabled2():
            return "TILEOPS_DELTANET_V6W2 is off; v6w/v6/v1 serves"
        reason = _check_wide(call)
        if reason is not None:
            return reason
        splits = _splitv_wide()
        if splits < 1 or call.dim_v % splits:
            return (
                f"TILEOPS_DELTANET_V6W_SPLITV={splits!r} cannot split dim_v={call.dim_v} into "
                "Cube-width V tiles"
            )
        dv_sub = call.dim_v // splits
        if dv_sub % 16:
            return f"TILEOPS_DELTANET_V6W_SPLITV={splits!r} gives dv_sub={dv_sub}, not a multiple of 16"
        if dv_sub > 128:
            return (
                "v6w2's walk needs dv_sub <= 128 (the h L0B operand is (DK, dv_sub) fp32), "
                f"got dim_v={call.dim_v}, splits={splits} (dv_sub={dv_sub})"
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
        self._prep = _prep_wide2(
            self._heads, self._chunks, call.chunk_size, call.dim_k, call.dim_v, self.dtype_str
        )
        self._split_v = _splitv_wide()
        self._walk = _walk_wide(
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


register_kernel_type("DeltaNetChunkFwdOp", "ascend-v6w2", AscendDeltaNetChunkV6w2Kernel)

# v6w3 (fp16 wide chain) is COW and not imported by the shared package init; load it
# only when its gate is on, so the default import closure and the existing routes stay
# byte-identical to the submitted package.
if os.environ.get("TILEOPS_DELTANET_V6W3", "1") in ("1", "true", "True"):
    from tileops.kernels.ascend.linear_attention import deltanet_chunk_v6w3  # noqa: F401
