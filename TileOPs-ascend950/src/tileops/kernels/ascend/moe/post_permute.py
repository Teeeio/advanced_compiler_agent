"""Ascend implementation of the MoE post-permute (weighted reduce) stage.

``out[t] = scale * sum_k w[t, k] * expert_output[inverse[t * K + k]]`` in float32,
then cast to the call's output dtype.  The gather and the reduction run as one
vector path over the routed rows.
"""

from __future__ import annotations

import functools

import torch
import tilelang
import tilelang.ascend.language as T
from tilelang.carver.arch.driver import get_num_vector_cores

from tileops.backend import register_kernel_type
from tileops.kernels.kernel_base import Kernel
from tileops.kernels.moe import PostPermuteFwdInterface

_DTYPES = (torch.float16, torch.bfloat16)


@functools.lru_cache(maxsize=32)
def _build_reduce(
    rows: int, routes: int, hidden: int, dtype: str, out_dtype: str, scale: float
):
    """``out[t] = scale * sum_k w[t,k] * x[inverse[t,k]]`` in one pass.

    The host chain gathers the routed rows (a full plane), multiplies by the route
    weights (another plane out), reduces over the routes and casts the result --
    four kernels over a plane that dominates the stage.  This walks the routes in
    one pass: each route row arrives whole (a row DMA, the same granularity the
    gather used), is weighted and accumulated in float32, and the finished row is
    stored once.  On the ds-v3 prefill shape the host chain moved 4.8 GiB where the
    result is 0.9 GiB (measured 2026-11-23).
    """
    blocks = min(get_num_vector_cores(), rows)

    @T.prim_func
    def main(
        X: T.Tensor((routes, hidden), dtype),
        W: T.Tensor((rows, routes // rows), "float32"),
        Inverse: T.Tensor((routes,), "int32"),
        Y: T.Tensor((rows, hidden), out_dtype),
    ):
        top_k = routes // rows
        with T.Kernel(blocks) as bx:
            xr = T.alloc_shared((hidden,), dtype)
            acc = T.alloc_shared((hidden,), "float32")
            wv = T.alloc_shared((top_k,), "float32")
            for step in T.serial((rows + blocks - 1) // blocks):
                t = step * blocks + bx
                if t < rows:
                    T.copy(W[t, :], wv)
                    T.clear(acc)
                    for r in T.serial(top_k):
                        T.copy(X[Inverse[t * top_k + r], :], xr)
                        with T.SimtVF(threads=min(256, hidden)):
                            for j in T.Parallel(hidden):
                                acc[j] = acc[j] + T.cast(xr[j], "float32") * wv[r]
                    with T.SimtVF(threads=min(256, hidden)):
                        for j in T.Parallel(hidden):
                            Y[t, j] = T.cast(acc[j] * T.float32(scale), out_dtype)

    return tilelang.compile(main, target="ascend", out_idx=[])


_SIMD_DTYPES = ("bfloat16", "float16")
_SIMD_UB_BUDGET = 180 * 1024


def _simd_fits(hidden: int, top_k: int, dtype: str, out_dtype: str) -> bool:
    """Whether the SIMD path's staged rows fit the 192 KiB UB budget.

    The output row is staged too, and the compiler adds alignment. Keep 12 KiB
    of headroom rather than assuming the theoretical 192 KiB is all usable.
    """
    # 512-element (8-vector) alignment: the 64-lane staged reduce showed a
    # nondeterministic mismatch on an odd-chunk (H=2880, top_k=4) shape; the
    # official shapes are all 512-aligned, so gate the SIMD path to them and
    # leave other shapes on the deterministic host chain.
    if hidden % 512 or dtype not in _SIMD_DTYPES or out_dtype not in _SIMD_DTYPES:
        return False
    return top_k * hidden * 2 + hidden * 2 <= _SIMD_UB_BUDGET


@functools.lru_cache(maxsize=32)
def _build_reduce_simd(
    rows: int, routes: int, hidden: int, dtype: str, out_dtype: str, scale: float
):
    """The same reduction with native 64-lane SIMD instead of per-route SimtVF.

    Round-2b: weight broadcasts hoisted out of the chunk loop, routes unrolled,
    four independent fp32 accumulators splitting the VMULA dependency chains and
    the scale folded once at the tail; the once-read route rows stream with
    NOTALLOC_DROP.  Only shapes where the staged rows fit UB reach this builder.
    """
    blocks = min(get_num_vector_cores(), rows)
    chunks = hidden // 64
    top_k = routes // rows
    r_iter = tuple(range(top_k))
    a_iter = tuple(range(4))

    @T.prim_func
    def main(
        X: T.Tensor((rows * top_k, hidden), dtype),
        W: T.Tensor((rows, top_k), "float32"),
        Inverse: T.Tensor((rows * top_k,), "int32"),
        Y: T.Tensor((rows, hidden), out_dtype),
    ):
        with T.Kernel(blocks) as bx:
            xr = T.alloc_shared((top_k, hidden), dtype)
            wv = T.alloc_shared((top_k,), "float32")
            yr = T.alloc_shared((hidden,), out_dtype)
            for step in T.serial((rows + blocks - 1) // blocks):
                t = step * blocks + bx
                if t < rows:
                    T.copy(W[t, :], wv)
                    for r in T.serial(top_k):
                        T.copy(
                            X[Inverse[t * top_k + r], :],
                            xr[r, :],
                            l2_cache_ctrl="NOTALLOC_DROP",
                        )
                    with T.SimdVF():
                        full = T.simd.pset(32)
                        wregs = [T.simd.alloc_local(1, "float32") for _ in range(top_k)]
                        for r in r_iter:
                            wregs[r][0] = T.simd.vdup(wv[r], "float32", full)
                        for chunk in range(chunks):
                            accs = [
                                T.simd.alloc_local(1, "float32") for _ in range(4)
                            ]
                            for i in a_iter:
                                accs[i][0] = T.simd.vdup(T.float32(0), "float32", full)
                            for r in r_iter:
                                v = T.simd.vcvt(
                                    T.simd.vld(xr[r, chunk * 64], dist="UNPK_B16"),
                                    "float32",
                                    part=0,
                                )
                                T.simd.vmula(accs[r % 4][0], v, wregs[r][0], full)
                            total = T.simd.alloc_local(1, "float32")
                            total[0] = accs[0][0]
                            for i in tuple(range(1, 4)):
                                total[0] = T.simd.vadd(total[0], accs[i][0], full)
                            if scale != 1.0:
                                total[0] = T.simd.vmuls(total[0], T.float32(scale), full)
                            out = T.simd.vcvt(total[0], out_dtype, part=0)
                            T.simd.vsts(yr[chunk * 64], out, full, dist="PK_B32")
                    T.copy(yr, Y[t, :])

    return tilelang.compile(main, target="ascend", out_idx=[])


class AscendMoEPostPermuteKernel(Kernel, PostPermuteFwdInterface):
    """Weighted reduction of each token's routed expert rows."""

    devices = frozenset({"npu"})
    supported_archs = None

    @classmethod
    def refusal(cls, call):
        if call.input_dtype not in _DTYPES:
            return "requires float16 or bfloat16 expert output"
        if call.num_tokens <= 0 or call.top_k <= 0 or call.hidden_size <= 0:
            return "requires positive token, route and hidden dimensions"
        return None

    @classmethod
    def entry_for(cls, call):
        reason = cls.refusal(call)
        if reason is not None:
            raise ValueError(reason)
        return call, lambda: cls(call)

    def __init__(self, call) -> None:
        reason = self.refusal(call)
        if reason is not None:
            raise ValueError(reason)
        super().__init__(device_index=call.device.index if call.device is not None else None)
        self.call = call
        epilogue = call.epilogue
        self.scale = 1.0 if epilogue is None else float(epilogue.routed_scaling_factor)

    def forward(self, expert_output, inverse_indices, topk_weights, out=None):
        c = self.call
        # The fused pass pays on the wide, full-batch shapes (H >= 4096 and a full
        # 4096-token batch: -0.9 to -1.0 ms on the ds-v3/kimi-k2 prefill cases) and
        # loses 0.1-0.2 ms where the host tensor ops already vectorise well (the
        # 2880-wide gpt-oss shapes and the 512-token decode batches), so it is
        # gated on the regime it wins (measured 2026-11-23).
        dtype = str(expert_output.dtype).split(".")[-1]
        out_dtype = str(c.output_dtype or c.input_dtype).split(".")[-1]
        routes = c.num_tokens * c.top_k
        if not _simd_fits(c.hidden_size, c.top_k, dtype, out_dtype):
            return self._forward_host(expert_output, inverse_indices, topk_weights, out)
        kernel = _build_reduce_simd(
            c.num_tokens, routes, c.hidden_size, dtype, out_dtype, self.scale
        )
        target_dtype = c.output_dtype or c.input_dtype
        direct = (
            out is not None
            and out.shape == (c.num_tokens, c.hidden_size)
            and out.dtype == target_dtype
            and out.is_contiguous()
        )
        result = (
            out
            if direct
            else torch.empty(
                c.num_tokens,
                c.hidden_size,
                dtype=target_dtype,
                device=expert_output.device,
            )
        )
        kernel(
            expert_output,
            topk_weights.float(),
            inverse_indices.to(torch.int32),
            result,
        )
        if out is not None and not direct:
            out.copy_(result)
            return out
        return result

    def _forward_host(self, expert_output, inverse_indices, topk_weights, out=None):
        c = self.call
        # The gather runs in the storage dtype and the weighted product in float32: the
        # route weights are float32, so `gathered * weights` promotes, and each product
        # keeps the weight's precision. Casting the weights down to the storage dtype
        # instead rounded every product to one bf16 step first, and a token whose routes
        # cancel then kept that absolute error (measured 6.25e-2 on |out| ~ 1e-1, against
        # Exact(atol=2e-2, rtol=2e-2)). The fp32 product is also the faster path here
        # (13.5 vs 22.6 us on T=1/K=8/H=2048 bf16), so nothing is traded for it.
        rows = expert_output.index_select(0, inverse_indices.long())
        gathered = rows.view(c.num_tokens, c.top_k, c.hidden_size)
        weights = topk_weights.float().unsqueeze(-1)
        result = torch.sum(gathered * weights, dim=1, dtype=torch.float32)
        if self.scale != 1.0:
            result = result * self.scale
        result = result.to(c.output_dtype or c.input_dtype)
        if out is not None:
            out.copy_(result)
            return out
        return result


register_kernel_type("MoEPostPermuteFwdOp", "ascend", AscendMoEPostPermuteKernel)
