"""Ascend 950 chunked ungated delta-rule forward, v6w: v6's Cube pipeline for DK=DV=128.

v6 refuses every ``dim_k``/``dim_v`` above 64, which is why the manifest's
``deltanet-1.3b-train`` (B=1, H=16, L=256, DK=DV=128, C=64, bf16) falls all the way back to
the elementwise v1 (11.02 ms, MBU 0.07%).  v6w keeps v6's algorithm for the two phases that
do not depend on the width (``_o4`` is imported unchanged, ``_walk_wide`` is v6's ``_walk6``
with L0 versions adjusted) and only replaces the chunk preparation, whose tiles now carry
DK/DV = 128 instead of C = 64.

The budget with C=64, DK=DV=128 (limits: UB 248 KiB / 216 KiB launchable, L0A/L0B 64 KiB,
L0C 256 KiB)::

    L0B  gb_l0 (Gram B, bf16, transposed) 16 + nb_l0 (Neumann B, fp32) 16
         + bu_l0 (w/u B, fp32, C x 128) 32                              = 64 KB
    L0A  a_l0 (A_inv, fp32) 16 + ga_l0 (Gram A, bf16) 16               = 32 KB
    L0C  acc (C,C) 16 + accw (C,128) 32                                = 48 KB
    L1   k 16 + bk 32 + bv 32 + ainv_l1 16 + n_l1 16                   = 112 KB
    UB   k_st+v_st 32, fb 32, npow+ainv+dr 24, dw 16, w16 8            = 112 KB

The Gram is one bf16 Cube product ``k k^T`` (k is bf16 already, the Cube accumulates in
fp32) and beta is applied per row in fp32 afterwards: ``(beta k) k^T == beta (k k^T)``.
That avoids the two fp32 k halves (and their UB -> L1 nd2nz temps), and with a bf16 Gram
operand the L0B budget is gb 16 + nb 16 + bu 32 = 64 KB -- the same exact fit as v6's
prep6 -- so ``w = A_inv (beta k)`` and ``u = A_inv (beta v)`` are two full (C, C) @ (C, 128)
products.  Product count per chunk: Gram 1 + Neumann 10 + w 1 + u 1 = 13 (v6 prep6 is 12).
The Neumann doubling is verbatim v6 (``A_inv`` is C x C in both).

The walk's V split is chosen by the new ``TILEOPS_DELTANET_V6W_SPLITV`` (default 1 for the
wide case: grid = heads = 16, one wave; v6's ``CVGQA_DN_SPLITV`` default of 2 would give 32
blocks = 28 + 4 two waves and measured 31.2 vs 27.5 us).  One walk block owns dv_sub=128, so
``h_l0`` = (128,128) fp32 = 64 KB, i.e. the whole L0B; the compiler overlays it with
``vn_l0`` (their lifetimes do not overlap).  ``_walk_wide`` keeps ``w_l0`` and ``k_l0`` at
one buffer version: two versions would need 2 x 32 KB + 2 x 16 KB = 96 KB of the 64 KB L0A.

``TILEOPS_DELTANET_V6W=1`` turns the implementation on (default off, the file is not
imported by the package, so the default route -- ascend-v6 for the 8 train cases and
ascend v1 for 1.3b -- is untouched).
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
    _o4,
)
from tileops.kernels.kernel_base import Kernel
from tileops.kernels.linear_attention.call_spec import (
    DeltaNetChunkCall,
    DeltaNetChunkFwdInterface,
)

__all__ = ["AscendDeltaNetChunkV6wKernel"]

# The wide shape this file is budgeted for: C=64, DK=DV=128 (see module docstring).
_WIDE_CHUNK = 64
_WIDE_DIM = 128


def _enabled() -> bool:
    """Whether the env-gated wide preparation serves (``TILEOPS_DELTANET_V6W=1``)."""
    return os.environ.get("TILEOPS_DELTANET_V6W", "0") in ("1", "true", "True")


def _splitv_wide() -> int:
    """V split for the wide walk (``TILEOPS_DELTANET_V6W_SPLITV``, default 1 = one wave)."""
    raw = os.environ.get("TILEOPS_DELTANET_V6W_SPLITV", "1") or "1"
    try:
        return int(raw)
    except ValueError:
        return -1


def _check_wide(call: DeltaNetChunkCall) -> str | None:
    """Why v6w cannot serve this call, or ``None``."""
    if call.seq_len % call.chunk_size:
        return f"requires seq_len divisible by chunk_size, got {call.seq_len}"
    if call.chunk_size != _WIDE_CHUNK:
        return (
            f"v6w keeps v6's C={_WIDE_CHUNK} Neumann chain, got chunk_size={call.chunk_size}"
        )
    if call.dim_k != _WIDE_DIM or call.dim_v != _WIDE_DIM:
        return (
            f"v6w is budgeted for DK=DV={_WIDE_DIM} (half tiles of C=64), "
            f"got dim_k={call.dim_k}, dim_v={call.dim_v}"
        )
    return None


@functools.lru_cache(maxsize=32)
def _prep_wide(heads: int, num_chunks: int, c: int, dk: int, dv: int, dtype: str):
    """v6's Cube preparation for a (C=64, DK=DV=128) chunk: ``A_inv``, ``w`` and ``u``.

    The Gram is one bf16 Cube product ``k k^T`` with beta applied per row in fp32
    afterwards; ``w = A_inv (beta k)`` and ``u = A_inv (beta v)`` are two full (C, DK)
    products -- with the Gram's bf16 operand the L0B budget is gb 16 + nb 16 + bu 32 = 64 KB,
    the same exact fit as v6's prep6.  The Neumann doubling is unchanged from v6.
    """
    blocks = heads * num_chunks
    rounds = (c - 1).bit_length() - 1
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

            k_st = T.alloc_shared((c, dk), dtype)
            v_st = T.alloc_shared((c, dv), dtype)
            b_st = T.alloc_shared((c,), dtype)
            # fb carries beta*k, then (after the whole Gram + Neumann section) beta*v.
            fb = T.alloc_shared((c, dk), "float32")
            npow = T.alloc_shared((half, c), "float32")
            ainv = T.alloc_shared((half, c), "float32")
            dr = T.alloc_shared((half, c), "float32")
            dw = T.alloc_shared((half, dk), "float32")
            w16 = T.alloc_shared((half, dk), dtype)

            k_l1 = T.alloc_l1((c, dk), dtype)
            bk_l1 = T.alloc_l1((c, dk), "float32")
            bv_l1 = T.alloc_l1((c, dv), "float32")
            ainv_l1 = T.alloc_l1((c, c), "float32")
            n_l1 = T.alloc_l1((c, c), "float32")
            a_l0 = T.alloc_l0a((c, c), "float32")
            ga_l0 = T.alloc_l0a((c, dk), dtype)
            gb_l0 = T.alloc_l0b((c, dk), dtype)
            nb_l0 = T.alloc_l0b((c, c), "float32")
            bu_l0 = T.alloc_l0b((c, dk), "float32")
            acc = T.alloc_l0c((c, c), "float32")
            accw = T.alloc_l0c((c, dk), "float32")

            T.annotate_buffer_versions(
                {k_st: 1, v_st: 1, b_st: 1, fb: 1, npow: 1, ainv: 1, dr: 1, dw: 1,
                 w16: 1, k_l1: 1, bk_l1: 1, bv_l1: 1, ainv_l1: 1, n_l1: 1, a_l0: 1,
                 ga_l0: 1, gb_l0: 1, nb_l0: 1, bu_l0: 1, acc: 1, accw: 1}
            )

            T.copy(k[base : base + c, 0:dk], k_st)
            T.copy(k[base : base + c, 0:dk], k_l1)
            T.copy(v[base : base + c, 0:dv], v_st)
            T.copy(beta[base : base + c], b_st)

            # beta*k -> fp32 L1 (for w).  fb is overwritten with beta*v only after the
            # Gram + Neumann section, the same staging-reuse v6's prep6 uses.
            with T.SimtVF(threads=_THREADS):
                for i, d in T.Parallel(c, dk):
                    fb[i, d] = T.cast(k_st[i, d], "float32") * T.cast(b_st[i], "float32")
            T.copy(fb, bk_l1)

            # Gram = k k^T (bf16 Cube product, fp32 accumulation), then N = tril(beta * Gram, -1).
            T.copy(k_l1, ga_l0)
            T.copy(k_l1, gb_l0)
            T.gemm(ga_l0, gb_l0, acc, transpose_B=True, clear_accum=True)
            T.dual_copy(acc, dr)
            with T.SimtVF(threads=_THREADS):
                for i, j in T.Parallel(half, c):
                    row = sid * half + i
                    gv = dr[i, j] * T.cast(b_st[row], "float32")
                    nv = T.if_then_else(j < row, gv, 0.0)
                    npow[i, j] = nv
                    ainv[i, j] = T.if_then_else(row == j, 1.0, 0.0) - nv

            # (I + N)^-1 by Neumann doubling, verbatim v6 (A_inv is C x C).
            for _ in range(rounds):
                T.dual_copy(npow, n_l1)
                T.copy(n_l1, a_l0)
                T.copy(n_l1, nb_l0)
                T.gemm(a_l0, nb_l0, acc, transpose_B=False, clear_accum=True)
                T.dual_copy(acc, dr)
                with T.SimtVF(threads=_THREADS):
                    for i, j in T.Parallel(half, c):
                        npow[i, j] = dr[i, j]
                T.dual_copy(ainv, ainv_l1)
                T.copy(ainv_l1, a_l0)
                T.dual_copy(npow, n_l1)
                T.copy(n_l1, nb_l0)
                T.gemm(a_l0, nb_l0, acc, transpose_B=False, clear_accum=True)
                T.dual_copy(acc, dr)
                with T.SimtVF(threads=_THREADS):
                    for i, j in T.Parallel(half, c):
                        ainv[i, j] = ainv[i, j] + dr[i, j]

            # One bf16 publish tile: w16 carries A_inv first (for Aw/Au), then w, then u.
            with T.SimtVF(threads=_THREADS):
                for i, j in T.Parallel(half, c):
                    w16[i, j] = T.cast(ainv[i, j], dtype)
            T.dual_copy(w16[0:half, 0:c], Aw[base : base + c, 0:c])
            T.dual_copy(w16[0:half, 0:c], Au[base : base + c, 0:c])

            # beta*v -> fp32 L1 (for u), staged into fb after the beta*k copy retired.
            with T.SimtVF(threads=_THREADS):
                for i, d in T.Parallel(c, dv):
                    fb[i, d] = T.cast(v_st[i, d], "float32") * T.cast(b_st[i], "float32")
            T.copy(fb, bv_l1)

            # w = A_inv (beta k), u = A_inv (beta v): full (C, C) @ (C, DK) products.
            T.dual_copy(ainv, ainv_l1)
            T.copy(ainv_l1, a_l0)
            T.copy(bk_l1, bu_l0)
            T.gemm(a_l0, bu_l0, accw, transpose_B=False, clear_accum=True)
            T.dual_copy(accw, dw)
            with T.SimtVF(threads=_THREADS):
                for i, d in T.Parallel(half, dk):
                    w16[i, d] = T.cast(dw[i, d], dtype)
            T.dual_copy(w16, w[base : base + c, 0:dk])
            T.dual_copy(dw, w32[base : base + c, 0:dk])

            T.copy(bv_l1, bu_l0)
            T.gemm(a_l0, bu_l0, accw, transpose_B=False, clear_accum=True)
            T.dual_copy(accw, dw)
            with T.SimtVF(threads=_THREADS):
                for i, d in T.Parallel(half, dv):
                    w16[i, d] = T.cast(dw[i, d], dtype)
            T.dual_copy(w16, u[base : base + c, 0:dv])
            T.dual_copy(dw, u32[base : base + c, 0:dv])

    return tilelang.compile(main, target="ascend", out_idx=[3, 4, 5, 6, 7, 8])


@functools.lru_cache(maxsize=32)
def _walk_wide(heads: int, num_chunks: int, c: int, dk: int, dv: int, dtype: str, splits: int = 1):
    """The serial state walk on the Cube: two products per chunk, ``S`` and ``v_new`` out.

    v6w copy of v6's ``_walk6``: at DK=DV=128 the two-version w_l0 (C, DK)
    fp32 would be 2 x 32 KB plus k_l0 2 x 16 KB = 96 KB of the 64 KB L0A;
    w_l0 and k_l0 therefore keep one version here.

    ``splits`` is the optional V-column split (``CVGQA_DN_SPLITV``, default 1 = v4's walk):
    the recurrence matrix ``I - k^T w`` is shared by every V column, so the columns of
    ``h`` are independent and the grid becomes ``heads * splits``.  Block ``bx`` owns head
    ``bx // splits`` and columns ``(bx % splits) * (dv // splits)`` onward; ``w`` and ``k``
    are still read whole by every split, while ``u``, ``v_new``, ``S`` and the fp32 state
    are sliced.  ``dv // splits`` must be a multiple of 16 for the Cube.
    """
    dv_sub = dv // splits
    half_k = dk // 2
    half_c = c // 2
    rows = heads * num_chunks * c
    srows = heads * (num_chunks + 1) * dk

    @T.prim_func
    def main(
        k: T.Tensor((rows, dk), dtype),
        w32: T.Tensor((rows, dk), "float32"),
        u32: T.Tensor((rows, dv), "float32"),
        S: T.Tensor((srows, dv), "float32"),
        vn: T.Tensor((rows, dv), dtype),
    ):
        with T.MixedKernel(heads * splits, sids=2) as (bx, sid):
            head = bx // splits
            v0 = (bx % splits) * dv_sub
            h_ub = T.alloc_shared((half_k, dv_sub), "float32")
            hh_ub = T.alloc_shared((half_k, dv_sub), "float32")
            u_ub = T.alloc_shared((half_c, dv_sub), "float32")
            vn_ub = T.alloc_shared((half_c, dv_sub), "float32")
            vn16_ub = T.alloc_shared((half_c, dv_sub), dtype)

            h_l1 = T.alloc_l1((dk, dv_sub), "float32")
            vn_l1 = T.alloc_l1((c, dv_sub), dtype)
            w_l1 = T.alloc_l1((c, dk), "float32")
            k_l1 = T.alloc_l1((c, dk), dtype)

            w_l0 = T.alloc_l0a((c, dk), "float32")
            h_l0 = T.alloc_l0b((dk, dv_sub), "float32")
            vn_l0 = T.alloc_l0b((c, dv_sub), dtype)
            k_l0 = T.alloc_l0a((c, dk), dtype)
            acc = T.alloc_l0c((c, dv_sub), "float32")
            acc2 = T.alloc_l0c((dk, dv_sub), "float32")

            T.annotate_buffer_versions(
                {h_ub: 1, hh_ub: 1, u_ub: 2, vn_ub: 1, vn16_ub: 1,
                 h_l1: 1, vn_l1: 1, w_l1: 2, k_l1: 2,
                 w_l0: 1, h_l0: 1, vn_l0: 1, k_l0: 1, acc: 1, acc2: 1}
            )

            with T.SimtVF(threads=_THREADS):
                for i, j in T.Parallel(half_k, dv_sub):
                    h_ub[i, j] = 0.0
            T.dual_copy(
                h_ub,
                S[head * (num_chunks + 1) * dk : head * (num_chunks + 1) * dk + dk, v0 : v0 + dv_sub],
            )

            for chunk in T.serial(num_chunks):
                base = (head * num_chunks + chunk) * c
                srow = (head * (num_chunks + 1) + chunk) * dk
                T.copy(w32[base : base + c, 0:dk], w_l1)
                T.copy(w_l1, w_l0)
                T.copy(u32[base + sid * half_c : base + (sid + 1) * half_c, v0 : v0 + dv_sub], u_ub)
                T.copy(k[base : base + c, 0:dk], k_l1)
                T.copy(k_l1, k_l0)

                T.dual_copy(h_ub, h_l1)
                T.copy(h_l1, h_l0)
                T.gemm(w_l0, h_l0, acc, transpose_B=False, clear_accum=True)
                T.dual_copy(acc, vn_ub)
                with T.SimtVF(threads=_THREADS):
                    for i, j in T.Parallel(half_c, dv_sub):
                        vn_ub[i, j] = u_ub[i, j] - vn_ub[i, j]
                        vn16_ub[i, j] = T.cast(vn_ub[i, j], dtype)

                T.dual_copy(vn16_ub, vn[base : base + c, v0 : v0 + dv_sub])
                T.dual_copy(vn16_ub, vn_l1)
                T.copy(vn_l1, vn_l0)
                T.gemm(k_l0, vn_l0, acc2, transpose_A=True, clear_accum=True)
                T.dual_copy(acc2, hh_ub)
                with T.SimtVF(threads=_THREADS):
                    for i, j in T.Parallel(half_k, dv_sub):
                        h_ub[i, j] = h_ub[i, j] + hh_ub[i, j]

                T.dual_copy(h_ub, S[srow + dk : srow + 2 * dk, v0 : v0 + dv_sub])

    return tilelang.compile(main, target="ascend", out_idx=[3, 4])


class AscendDeltaNetChunkV6wKernel(Kernel, DeltaNetChunkFwdInterface):
    """v6's Cube pipeline generalized to DK=DV=128 (chunk_size 64)."""

    devices: ClassVar[frozenset[str]] = frozenset({"npu"})
    preferred_over: ClassVar[frozenset[str]] = frozenset(
        {"ascend", "ascend-v2", "ascend-v4", "ascend-v6"}
    )

    @classmethod
    def refusal(cls, call: DeltaNetChunkCall) -> str | None:
        if not _enabled():
            return "TILEOPS_DELTANET_V6W is off; v6/v1 serves"
        reason = _check_wide(call)
        if reason is not None:
            return reason
        splits = _splitv_wide()
        if splits < 1 or call.dim_v % splits:
            return (
                f"TILEOPS_DELTANET_V6W_SPLITV={splits!r} cannot split dim_v={call.dim_v} into Cube-width "
                "V tiles"
            )
        dv_sub = call.dim_v // splits
        if dv_sub % 16:
            return (
                f"TILEOPS_DELTANET_V6W_SPLITV={splits!r} gives dv_sub={dv_sub}, not a multiple of 16"
            )
        if dv_sub > 128:
            return (
                f"v6w's walk needs dv_sub <= 128 (the h L0B operand is (DK, dv_sub) fp32), "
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
        self._prep = _prep_wide(
            self._heads, self._chunks, call.chunk_size, call.dim_k, call.dim_v, self.dtype_str
        )
        self._split_v = _splitv_wide()
        self._walk = _walk_wide(
            self._heads, self._chunks, call.chunk_size, call.dim_k, call.dim_v,
            self.dtype_str, self._split_v,
        )
        self._o = _o4(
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


register_kernel_type("DeltaNetChunkFwdOp", "ascend-v6w", AscendDeltaNetChunkV6wKernel)
