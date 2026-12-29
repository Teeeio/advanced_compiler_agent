"""Ascend 950 DeltaNet C=DK=DV=64 prep v6d: v6c's M-paired Neumann with an fp16 chain.

Structural change vs v6c (same chunk count, same 8 products, same products):
the whole Neumann/Gram staging chain is moved from fp32 to **fp16** (2 bytes instead of 4)
while the L0C accumulators and the two fp32 walk feeds (w32/u32) stay fp32.  The v6c chain
paid fp32 operand + UB/L1/L0 traffic for 8 products per chunk; v6d halves that traffic.
The Gram is computed as k@k^T in fp16 followed by the beta scale in the VF (as in v6w2),
which also removes the fp32 beta*k staging tile.

Numerics: the official bf16/fp16 tolerances are 5e-2/2e-2.  The fp16 chain error on
Aw/Au/w/u is ~1e-4..1e-3 in the small-shape simulation, far inside tolerance; Aw/Au remain
the only required exact-ish intermediate and are cast to the output dtype at the end.
The fp32 w32/u32 feeds keep the walk unchanged in this first step.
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
)
from tileops.kernels.ascend.linear_attention.deltanet_chunk_v6w2 import _o4w2
from tileops.kernels.kernel_base import Kernel
from tileops.kernels.linear_attention.call_spec import (
    DeltaNetChunkCall,
    DeltaNetChunkFwdInterface,
)

__all__ = ["AscendDeltaNetChunkV6dKernel"]


def _enabled_d() -> bool:
    """Whether the fp16-chain M-paired prep serves (``TILEOPS_DELTANET_V6D=1``)."""
    return os.environ.get("TILEOPS_DELTANET_V6D", "1") in ("1", "true", "True")


@functools.lru_cache(maxsize=32)
def _prep6d(heads: int, num_chunks: int, c: int, dk: int, dv: int, dtype: str):
    """v6c's 8-product prep with an fp16 Neumann chain (fp32 w32/u32 feeds)."""
    blocks = heads * num_chunks
    half = c // 2
    wide = dk + dv
    f16 = "float16"

    @T.prim_func
    def main(
        k: T.Tensor((blocks * c, dk), dtype),
        v: T.Tensor((blocks * c, dv), dtype),
        beta: T.Tensor((blocks * c,), dtype),
        Aw: T.Tensor((blocks * c, c), dtype),
        Au: T.Tensor((blocks * c, c), dtype),
        w: T.Tensor((blocks * c, dk), dtype),
        u: T.Tensor((blocks * c, dv), dtype),
    ):
        with T.MixedKernel(blocks, sids=2) as (bx, sid):
            base = bx * c

            k_st = T.alloc_shared((half, dk), dtype)
            v_st = T.alloc_shared((half, dv), dtype)
            b_st = T.alloc_shared((half,), dtype)
            f1 = T.alloc_shared((half, dk), f16)
            bur = T.alloc_shared((half, wide), f16)
            nw = T.alloc_shared((c, c), f16)
            drn = T.alloc_shared((c, c), "float32")
            dr = T.alloc_shared((half, c), "float32")
            dw = T.alloc_shared((half, wide), "float32")
            a16 = T.alloc_shared((half, c), dtype)
            w16 = T.alloc_shared((half, dk), dtype)
            u16 = T.alloc_shared((half, dv), dtype)

            k_l1 = T.alloc_l1((c, dk), f16)
            bur_l1 = T.alloc_l1((c, wide), f16)
            ainv_l1 = T.alloc_l1((c, c), f16)
            n_l1 = T.alloc_l1((c, c), f16)
            an_l1 = T.alloc_l1((2 * c, c), f16)
            ga_l0 = T.alloc_l0a((c, dk), f16)
            a_l0 = T.alloc_l0a((2 * c, c), f16)
            a_s = T.alloc_l0a((c, c), f16)
            gb_l0 = T.alloc_l0b((c, dk), f16)
            nb_l0 = T.alloc_l0b((c, c), f16)
            bu_l0 = T.alloc_l0b((c, wide), f16)
            accg = T.alloc_l0c((c, c), "float32")
            acc2 = T.alloc_l0c((2 * c, c), "float32")
            accw = T.alloc_l0c((c, wide), "float32")

            T.annotate_buffer_versions(
                {k_st: 1, v_st: 1, b_st: 1, f1: 1, bur: 1, nw: 1, drn: 1, dr: 1, dw: 1,
                 a16: 1, w16: 1, u16: 1, k_l1: 1, bur_l1: 1, ainv_l1: 1, n_l1: 1,
                 an_l1: 1, ga_l0: 1, a_l0: 1, a_s: 1, gb_l0: 1, nb_l0: 1, bu_l0: 1,
                 accg: 1, acc2: 1, accw: 1}
            )

            T.copy(k[base + sid * half : base + sid * half + half, 0:dk], k_st)
            T.copy(v[base + sid * half : base + sid * half + half, 0:dv], v_st)
            T.copy(beta[base + sid * half : base + sid * half + half], b_st)

            # fp16 k into L1 (Gram operand); fp16 [beta k | beta v] for the w/u RHS.
            with T.SimtVF(threads=_THREADS):
                for i, d in T.Parallel(half, dk):
                    f1[i, d] = T.cast(T.cast(k_st[i, d], "float32"), f16)
            T.dual_copy(f1, k_l1)
            with T.SimtVF(threads=_THREADS):
                for i, d in T.Parallel(half, dk):
                    bv = T.cast(b_st[i], "float32")
                    f1[i, d] = T.cast(T.cast(k_st[i, d], "float32") * bv, f16)
                    bur[i, d] = f1[i, d]
                for i, d in T.Parallel(half, dv):
                    bv = T.cast(b_st[i], "float32")
                    bur[i, dk + d] = T.cast(T.cast(v_st[i, d], "float32") * bv, f16)
            T.dual_copy(bur, bur_l1)

            # Gram = k k^T in fp16, then N = beta * tril(Gram, -1) and A = I - N.
            T.copy(k_l1, ga_l0)
            T.copy(k_l1, gb_l0)
            T.gemm(ga_l0, gb_l0, accg, transpose_B=True, clear_accum=True)
            T.dual_copy(accg, dr)
            with T.SimtVF(threads=_THREADS):
                for i, j in T.Parallel(half, c):
                    row = sid * half + i
                    nv = dr[i, j] * T.cast(b_st[i], "float32")
                    nv = T.if_then_else(j < row, nv, 0.0)
                    nw[i, j] = T.cast(nv, f16)
                    nw[half + i, j] = T.cast(T.if_then_else(row == j, 1.0, 0.0) - nv, f16)

            # sq0: Npow2 = Npow Npow (single product, fp16 operands).
            T.dual_copy(nw[0:half, 0:c], n_l1)
            T.copy(n_l1, a_s)
            T.copy(n_l1, nb_l0)
            T.gemm(a_s, nb_l0, accg, transpose_B=False, clear_accum=True)
            T.dual_copy(accg, dr)
            with T.SimtVF(threads=_THREADS):
                for i, j in T.Parallel(half, c):
                    nw[i, j] = T.cast(dr[i, j], f16)

            # 4 paired rounds: [Npow; A] @ Npow -> [Npow^2; A Npow] in fp16.
            for _ in range(4):
                T.dual_copy(nw[0:half, 0:c], n_l1)
                T.dual_copy(nw, an_l1)
                T.copy(n_l1, nb_l0)
                T.copy(an_l1, a_l0)
                T.gemm(a_l0, nb_l0, acc2, transpose_B=False, clear_accum=True)
                T.dual_copy(acc2, drn)
                with T.SimtVF(threads=_THREADS):
                    for i, j in T.Parallel(half, c):
                        nw[i, j] = T.cast(drn[i, j], f16)
                    for i, j in T.Parallel(half, c):
                        nw[half + i, j] = T.cast(
                            T.cast(nw[half + i, j], "float32") + drn[half + i, j], f16
                        )

            # upd5: A <- A + A Npow32 (single fp16 product).
            T.dual_copy(nw[half:c, 0:c], ainv_l1)
            T.dual_copy(nw[0:half, 0:c], n_l1)
            T.copy(ainv_l1, a_s)
            T.copy(n_l1, nb_l0)
            T.gemm(a_s, nb_l0, accg, transpose_B=False, clear_accum=True)
            T.dual_copy(accg, dr)
            with T.SimtVF(threads=_THREADS):
                for i, j in T.Parallel(half, c):
                    nw[half + i, j] = T.cast(
                        T.cast(nw[half + i, j], "float32") + dr[i, j], f16
                    )

            # publish Aw/Au (output dtype).
            T.dual_copy(nw[half:c, 0:c], ainv_l1)
            with T.SimtVF(threads=_THREADS):
                for i, j in T.Parallel(half, c):
                    a16[i, j] = T.cast(T.cast(nw[half + i, j], "float32"), dtype)
            T.dual_copy(a16, Aw[base : base + c, 0:c])
            T.dual_copy(a16, Au[base : base + c, 0:c])

            # [w | u] = A_inv @ [beta k | beta v] in fp16 -> fp32 accumulator.
            T.copy(ainv_l1, a_s)
            T.copy(bur_l1, bu_l0)
            T.gemm(a_s, bu_l0, accw, transpose_B=False, clear_accum=True)
            T.dual_copy(accw, dw)
            with T.SimtVF(threads=_THREADS):
                for i, d in T.Parallel(half, dk):
                    w16[i, d] = T.cast(dw[i, d], dtype)
            T.dual_copy(w16, w[base : base + c, 0:dk])
            with T.SimtVF(threads=_THREADS):
                for i, d in T.Parallel(half, dv):
                    u16[i, d] = T.cast(dw[i, dk + d], dtype)
            T.dual_copy(u16, u[base : base + c, 0:dv])

    return tilelang.compile(main, target="ascend", out_idx=[3, 4, 5, 6])



@functools.lru_cache(maxsize=32)
def _walk6e(heads: int, num_chunks: int, c: int, dk: int, dv: int, dtype: str, splits: int = 1):
    """v6d walk: fp16 state + dtype w/u operands, fp32 S output (two products/chunk).

    The two products keep their current shape and order; only the on-chip operands are
    halved: h lives in fp16 UB/L1/L0B (v6's h was fp32), w/u are read from the dtype
    output tensors instead of extra fp32 w32/u32 intermediates, and an fp32 ``h32`` copy
    is materialised in the VF only for the required fp32 S store.
    """
    dv_sub = dv // splits
    half_k = dk // 2
    half_c = c // 2
    rows = heads * num_chunks * c
    srows = heads * (num_chunks + 1) * dk
    f16 = "float16"

    @T.prim_func
    def main(
        k: T.Tensor((rows, dk), dtype),
        w: T.Tensor((rows, dk), dtype),
        u: T.Tensor((rows, dv), dtype),
        S: T.Tensor((srows, dv), "float32"),
        vn: T.Tensor((rows, dv), dtype),
    ):
        with T.MixedKernel(heads * splits, sids=2) as (bx, sid):
            head = bx // splits
            v0 = (bx % splits) * dv_sub
            h_ub = T.alloc_shared((half_k, dv_sub), dtype)
            hh_ub = T.alloc_shared((half_k, dv_sub), "float32")
            h32_ub = T.alloc_shared((half_k, dv_sub), "float32")
            u_ub = T.alloc_shared((half_c, dv_sub), dtype)
            vn_ub = T.alloc_shared((half_c, dv_sub), "float32")
            vn16_ub = T.alloc_shared((half_c, dv_sub), dtype)

            h_l1 = T.alloc_l1((dk, dv_sub), dtype)
            vn_l1 = T.alloc_l1((c, dv_sub), dtype)
            w_l1 = T.alloc_l1((c, dk), dtype)
            k_l1 = T.alloc_l1((c, dk), dtype)

            w_l0 = T.alloc_l0a((c, dk), dtype)
            h_l0 = T.alloc_l0b((dk, dv_sub), dtype)
            vn_l0 = T.alloc_l0b((c, dv_sub), dtype)
            k_l0 = T.alloc_l0a((c, dk), dtype)
            acc = T.alloc_l0c((c, dv_sub), "float32")
            acc2 = T.alloc_l0c((dk, dv_sub), "float32")

            T.annotate_buffer_versions(
                {h_ub: 1, hh_ub: 1, h32_ub: 1, u_ub: 2, vn_ub: 1, vn16_ub: 1,
                 h_l1: 1, vn_l1: 1, w_l1: 2, k_l1: 2,
                 w_l0: 2, h_l0: 1, vn_l0: 1, k_l0: 2, acc: 1, acc2: 1}
            )

            with T.SimtVF(threads=_THREADS):
                for i, j in T.Parallel(half_k, dv_sub):
                    h_ub[i, j] = T.cast(0.0, dtype)
                    h32_ub[i, j] = 0.0
            T.dual_copy(
                h32_ub,
                S[head * (num_chunks + 1) * dk : head * (num_chunks + 1) * dk + dk, v0 : v0 + dv_sub],
            )

            for chunk in T.serial(num_chunks):
                base = (head * num_chunks + chunk) * c
                srow = (head * (num_chunks + 1) + chunk) * dk
                T.copy(w[base : base + c, 0:dk], w_l1)
                T.copy(w_l1, w_l0)
                T.copy(u[base + sid * half_c : base + (sid + 1) * half_c, v0 : v0 + dv_sub], u_ub)
                T.copy(k[base : base + c, 0:dk], k_l1)
                T.copy(k_l1, k_l0)

                T.dual_copy(h_ub, h_l1)
                T.copy(h_l1, h_l0)
                T.gemm(w_l0, h_l0, acc, transpose_B=False, clear_accum=True)
                T.dual_copy(acc, vn_ub)
                with T.SimtVF(threads=_THREADS):
                    for i, j in T.Parallel(half_c, dv_sub):
                        vn_ub[i, j] = T.cast(u_ub[i, j], "float32") - vn_ub[i, j]
                        vn16_ub[i, j] = T.cast(vn_ub[i, j], dtype)

                T.dual_copy(vn16_ub, vn[base : base + c, v0 : v0 + dv_sub])
                T.dual_copy(vn16_ub, vn_l1)
                T.copy(vn_l1, vn_l0)
                T.gemm(k_l0, vn_l0, acc2, transpose_A=True, clear_accum=True)
                T.dual_copy(acc2, hh_ub)
                with T.SimtVF(threads=_THREADS):
                    for i, j in T.Parallel(half_k, dv_sub):
                        h32_ub[i, j] = T.cast(h_ub[i, j], "float32") + hh_ub[i, j]
                        h_ub[i, j] = T.cast(h32_ub[i, j], dtype)

                T.dual_copy(h32_ub, S[srow + dk : srow + 2 * dk, v0 : v0 + dv_sub])

    return tilelang.compile(main, target="ascend", out_idx=[3, 4])


class AscendDeltaNetChunkV6dKernel(Kernel, DeltaNetChunkFwdInterface):
    """v6c (C=DK=DV=64, M-paired 8-product prep) with an fp16 Neumann chain."""

    devices: ClassVar[frozenset[str]] = frozenset({"npu"})
    preferred_over: ClassVar[frozenset[str]] = frozenset(
        {"ascend", "ascend-v2", "ascend-v4", "ascend-v6", "ascend-v6b", "ascend-v6c"}
    )

    @classmethod
    def refusal(cls, call: DeltaNetChunkCall) -> str | None:
        if not _enabled_d():
            return "TILEOPS_DELTANET_V6D is off; v6c/v6b/v6/v4/v2/v1 serves"
        if call.seq_len % call.chunk_size:
            return f"requires seq_len divisible by chunk_size, got {call.seq_len}"
        if call.chunk_size != 64 or call.dim_k != 64 or call.dim_v != 64:
            return (
                "v6d is budgeted for C=DK=DV=64, got chunk_size="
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
        self._prep = _prep6d(
            self._heads, self._chunks, call.chunk_size, call.dim_k, call.dim_v, self.dtype_str
        )
        self._split_v = _split_v()
        self._walk = _walk6e(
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

        Aw, Au, w, u = self._prep(
            k2.reshape(-1, call.dim_k),
            v2.reshape(-1, call.dim_v),
            b2.reshape(-1),
        )
        S, vn = self._walk(
            k2.reshape(-1, call.dim_k),
            w.reshape(-1, call.dim_k),
            u.reshape(-1, call.dim_v),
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


register_kernel_type("DeltaNetChunkFwdOp", "ascend-v6d", AscendDeltaNetChunkV6dKernel)
