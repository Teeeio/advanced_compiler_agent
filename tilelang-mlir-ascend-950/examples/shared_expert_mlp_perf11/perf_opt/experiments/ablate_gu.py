"""Gate/up 3-tier ablation kernels (stock tilelang) for Round 11 PMU/消融.

config["mode"]:
  - "dma": only A+Bg+Bu MTE2 copies into L1 (no gemm/epilogue)
  - "gemm_fix": copies + two gemms + fixpipe RAW store (no dual_copy/SimdVF)
  - (full is measured through cand_k2.py in the same harness)
"""
import functools

import tilelang
import tilelang.ascend.language as T
import torch
import torch_npu  # noqa: F401


def _ceil_div(a, b):
    return -(-a // b)


def _shape_cfg(num_tokens, hidden_size, ffn_size):
    if num_tokens == 32 and hidden_size == 7168 and ffn_size == 2048:
        return 32, 80, 512, 2  # bm, bn, bk, ns
    if num_tokens == 32 and hidden_size == 5120 and ffn_size == 1536:
        return 32, 64, 512, 2
    raise ValueError(f"unsupported ablation shape: {num_tokens}x{hidden_size}x{ffn_size}")


@functools.lru_cache(maxsize=32)
def _build(m, H, S, dtype, bm, bn, bk, ns, mode):
    nt = _ceil_div(S, bn)

    if mode == "dma":
        @T.prim_func
        def gu_dma(
            A: T.Tensor((m, H), dtype),
            W: T.Tensor((2 * S, H), dtype),
            OUT: T.Tensor((m, 2 * S), dtype),
        ):
            with T.Kernel(nt) as bid:
                a1 = T.alloc_l1((bm, bk), dtype)
                bg = T.alloc_l1((bn, bk), dtype)
                bu = T.alloc_l1((bn, bk), dtype)
                T.annotate_buffer_versions({a1: ns, bg: ns, bu: ns})
                n0 = bid * bn
                an = T.min(bn, S - n0)
                for step in T.Pipelined(H // bk, num_stages=ns):
                    k0 = step * bk
                    T.copy(A[0:bm, k0 : k0 + bk], a1)
                    T.copy(W[n0 : n0 + an, k0 : k0 + bk], bg[:an, :])
                    T.copy(W[S + n0 : S + n0 + an, k0 : k0 + bk], bu[:an, :])
                # pure DMA tier: copies to L1 are side-effecting MTE2 intrinsics

        return tilelang.compile(gu_dma, target="ascend", out_idx=-1)

    if mode == "gemm_fix":
        @T.prim_func
        def gu_gemm_fix(
            A: T.Tensor((m, H), dtype),
            W: T.Tensor((2 * S, H), dtype),
            OUT: T.Tensor((m, 2 * S), dtype),
        ):
            with T.Kernel(nt) as bid:
                a1 = T.alloc_l1((bm, bk), dtype)
                bg = T.alloc_l1((bn, bk), dtype)
                bu = T.alloc_l1((bn, bk), dtype)
                cg = T.alloc_l0c((bm, bn), "float32")
                cu = T.alloc_l0c((bm, bn), "float32")
                T.annotate_buffer_versions({a1: ns, bg: ns, bu: ns})
                n0 = bid * bn
                an = T.min(bn, S - n0)
                for step in T.Pipelined(H // bk, num_stages=ns):
                    k0 = step * bk
                    T.copy(A[0:bm, k0 : k0 + bk], a1)
                    T.copy(W[n0 : n0 + an, k0 : k0 + bk], bg[:an, :])
                    T.copy(W[S + n0 : S + n0 + an, k0 : k0 + bk], bu[:an, :])
                    T.gemm(a1, bg, cg, transpose_B=True, clear_accum=(step == 0))
                    T.gemm(a1, bu, cu, transpose_B=True, clear_accum=(step == 0))
                T.copy(cg, OUT[0:bm, n0 : n0 + an], l2_cache_ctrl="WBH_FV")
                T.copy(cu, OUT[0:bm, S + n0 : S + n0 + an], l2_cache_ctrl="WBH_FV")

        return tilelang.compile(gu_gemm_fix, target="ascend", out_idx=-1)

    raise ValueError(mode)


class _Runner:
    def __init__(self, fn, mode):
        self.fn = fn
        self.mode = mode
        self.resolved_config = {"ablate_mode": mode}

    def __call__(self, hidden, w_gate_up, w_down):
        return self.fn(hidden, w_gate_up)


def build_kernel(num_tokens, hidden_size, ffn_size, dtype_str, config=None):
    cfg = config or {}
    mode = cfg.get("mode", "dma")
    bm, bn, bk, ns = _shape_cfg(num_tokens, hidden_size, ffn_size)
    fn = _build(num_tokens, hidden_size, ffn_size, dtype_str, bm, bn, bk, ns, mode)
    return _Runner(fn, mode)
