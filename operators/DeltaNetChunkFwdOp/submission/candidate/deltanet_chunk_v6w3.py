"""Ascend 950 DeltaNet wide (C=64, DK=DV=128) v6w3: v6w2 with an fp16 on-chip chain.

v6w2's wide prep pays fp32 staging for the Neumann chain and two fp32 w/u feeds plus an
fp32 walk.  v6w3 applies the same structural downcast as v6d on the C=64 train path:
Gram keeps the dtype k operand (as v6w2), the whole Neumann chain is fp16, and the
fused ``[w | u] = A_inv @ [beta k | beta v]`` product is fp16 into an fp32 accumulator.
The wide L0B budget that forced v6w2's separate w/u products now fits the fused 256-column
RHS in fp16 (gb dtype 16 + nb fp16 8 + bu fp16 32 = 56 KB <= 64 KB), so prep goes 9 -> 8
products.  The walk keeps its two products but stores h in dtype (fp16 state for bf16,
fp16 for fp16), reads the dtype w/u outputs directly (no w32/u32), and materialises an
fp32 h32 copy only for the required fp32 S store.
"""

import functools
import os
from typing import ClassVar

import tilelang
import tilelang.ascend.language as T
import torch

from tileops.backend import register_kernel_type
from tileops.kernels.ascend.linear_attention.deltanet_chunk_v6 import _THREADS
from tileops.kernels.ascend.linear_attention.deltanet_chunk_v6w import (
    _WIDE_CHUNK,
    _WIDE_DIM,
    _check_wide,
    _splitv_wide,
)
from tileops.kernels.ascend.linear_attention.deltanet_chunk_v6w2 import _o4w2
from tileops.kernels.kernel_base import Kernel
from tileops.kernels.linear_attention.call_spec import (
    DeltaNetChunkCall,
    DeltaNetChunkFwdInterface,
)

__all__ = ["AscendDeltaNetChunkV6w3Kernel"]


def _enabled3() -> bool:
    """Whether the fp16-chain wide prep serves (``TILEOPS_DELTANET_V6W3=1``)."""
    return os.environ.get("TILEOPS_DELTANET_V6W3", "1") in ("1", "true", "True")


@functools.lru_cache(maxsize=32)
def _prep_wide3(heads: int, num_chunks: int, c: int, dk: int, dv: int, dtype: str):
    """v6w2's wide prep with an fp16 Neumann chain and one fused fp16 [w|u] product."""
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
            bur = T.alloc_shared((half, wide), f16)
            nw = T.alloc_shared((c, c), f16)
            drn = T.alloc_shared((c, c), "float32")
            dr = T.alloc_shared((half, c), "float32")
            dw = T.alloc_shared((half, wide), "float32")
            a16 = T.alloc_shared((half, c), dtype)
            w16 = T.alloc_shared((half, dk), dtype)
            u16 = T.alloc_shared((half, dv), dtype)

            k_l1 = T.alloc_l1((c, dk), dtype)
            bur_l1 = T.alloc_l1((c, wide), f16)
            ainv_l1 = T.alloc_l1((c, c), f16)
            n_l1 = T.alloc_l1((c, c), f16)
            an_l1 = T.alloc_l1((2 * c, c), f16)
            ga_l0 = T.alloc_l0a((c, dk), dtype)
            a_l0 = T.alloc_l0a((2 * c, c), f16)
            a_s = T.alloc_l0a((c, c), f16)
            gb_l0 = T.alloc_l0b((c, dk), dtype)
            nb_l0 = T.alloc_l0b((c, c), f16)
            bu_l0 = T.alloc_l0b((c, wide), f16)
            accg = T.alloc_l0c((c, c), "float32")
            acc2 = T.alloc_l0c((2 * c, c), "float32")
            accw = T.alloc_l0c((c, wide), "float32")

            T.annotate_buffer_versions(
                {k_st: 1, v_st: 1, b_st: 1, bur: 1, nw: 1, drn: 1, dr: 1, dw: 1,
                 a16: 1, w16: 1, u16: 1, k_l1: 1, bur_l1: 1, ainv_l1: 1, n_l1: 1,
                 an_l1: 1, ga_l0: 1, a_l0: 1, a_s: 1, gb_l0: 1, nb_l0: 1, bu_l0: 1,
                 accg: 1, acc2: 1, accw: 1}
            )

            T.copy(k[base + sid * half : base + sid * half + half, 0:dk], k_st)
            T.copy(k[base : base + c, 0:dk], k_l1)
            T.copy(v[base + sid * half : base + sid * half + half, 0:dv], v_st)
            T.copy(beta[base + sid * half : base + sid * half + half], b_st)

            # fp16 [beta k | beta v] for the fused w/u RHS (the Gram uses dtype k).
            with T.SimtVF(threads=_THREADS):
                for i, d in T.Parallel(half, dk):
                    bv = T.cast(b_st[i], "float32")
                    bur[i, d] = T.cast(T.cast(k_st[i, d], "float32") * bv, f16)
                for i, d in T.Parallel(half, dv):
                    bv = T.cast(b_st[i], "float32")
                    bur[i, dk + d] = T.cast(T.cast(v_st[i, d], "float32") * bv, f16)
            T.dual_copy(bur, bur_l1)

            # Gram = k k^T in dtype, then N = beta * tril(Gram, -1) and A = I - N in fp16.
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

            # sq0: Npow2 = Npow Npow (fp16 operands, fp32 accumulator).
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

            # upd5: A <- A + A Npow32.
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

            # fused [w | u] = A_inv @ [beta k | beta v] (8 products total).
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
def _walk_wide3(heads: int, num_chunks: int, c: int, dk: int, dv: int, dtype: str,
                splits: int = 1):
    """v6w2's walk with dtype h state, dtype w/u operands and an fp32 S store."""
    dv_sub = dv // splits
    half_k = dk // 2
    half_c = c // 2
    rows = heads * num_chunks * c
    srows = heads * (num_chunks + 1) * dk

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
                 w_l0: 1, h_l0: 1, vn_l0: 1, k_l0: 1, acc: 1, acc2: 1}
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


class AscendDeltaNetChunkV6w3Kernel(Kernel, DeltaNetChunkFwdInterface):
    """v6w2 (wide, 9-product prep) with an fp16 chain and fused w/u (8 products)."""

    devices: ClassVar[frozenset[str]] = frozenset({"npu"})
    preferred_over: ClassVar[frozenset[str]] = frozenset(
        {"ascend", "ascend-v2", "ascend-v4", "ascend-v6", "ascend-v6w", "ascend-v6w2"}
    )

    @classmethod
    def refusal(cls, call: DeltaNetChunkCall) -> str | None:
        if not _enabled3():
            return "TILEOPS_DELTANET_V6W3 is off; v6w2/v6w/v6/v1 serves"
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
                "v6w3's walk needs dv_sub <= 128 (the h L0B operand is (DK, dv_sub) dtype), "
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
        self._prep = _prep_wide3(
            self._heads, self._chunks, call.chunk_size, call.dim_k, call.dim_v, self.dtype_str
        )
        self._split_v = _splitv_wide()
        self._walk = _walk_wide3(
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


register_kernel_type("DeltaNetChunkFwdOp", "ascend-v6w3", AscendDeltaNetChunkV6w3Kernel)
