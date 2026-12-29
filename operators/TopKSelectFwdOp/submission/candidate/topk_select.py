"""Ascend 950 windowed top-k selection.

v1 delegates the selection itself to the device's ``torch.topk`` (CANN operator),
masking scores outside each row's window; the result matches the reference's
set/uniqueness/padding contract (indices are unsorted by design).
"""

from __future__ import annotations

from typing import ClassVar

import torch

from tileops.backend import register_kernel_type
from tileops.kernels.attention.topk_select import (
    TopKSelectCall,
    TopKSelectFwdInterface,
)
from tileops.kernels.kernel_base import Kernel

__all__ = ["AscendTopKSelectFwdKernel"]

# 单趟 SIMD 选择 kernel 的接线阈值：行数×行宽太小时 torch.topk 反而更快
# （smoke 1024x1024 = 1.05M 走原快路；wide 8192x4096 = 33.5M / b32-s2k 65536x8192
# = 537M 走 SIMD）。实测：SIMD 在 wide64k 0.36 ms vs torch.topk 2.3 ms，b32-s2k
# 2.65 ms vs 6.6 ms；smoke 形状 torch.topk ~0.03 ms 内核开销，SIMD 无优势。
_SIMD_MIN_ELEMS = 4_000_000
_SIMD_KERNELS: dict = {}


def _simd_kernel_for(call: TopKSelectCall):
    """按形状缓存 AscendTopKSelectSimdKernel（编译一次，重复用）。"""
    key = (call.batch, call.seq_len, call.seq_len_kv, call.topk)
    kern = _SIMD_KERNELS.get(key)
    if kern is None:
        from tileops.kernels.ascend.attention.topk_select_simd import (
            AscendTopKSelectSimdKernel,
        )

        kern = AscendTopKSelectSimdKernel(call)
        _SIMD_KERNELS[key] = kern
    return kern


class AscendTopKSelectFwdKernel(Kernel, TopKSelectFwdInterface):
    devices: ClassVar[frozenset[str]] = frozenset({"npu"})
    supported_archs = None

    @classmethod
    def refusal(cls, call: TopKSelectCall) -> str | None:
        if call.topk <= 0:
            return "requires a positive topk"
        if call.dtype != torch.float32:
            return f"requires float32 scores, got {call.dtype}"
        return None

    def __init__(self, call: TopKSelectCall) -> None:
        reason = self.refusal(call)
        if reason is not None:
            raise ValueError(reason)
        super().__init__(device_index=call.device.index if call.device is not None else None)
        self.call = call

    def forward(
        self, index_score: torch.Tensor, starts: torch.Tensor, ends: torch.Tensor
    ) -> torch.Tensor:
        call = self.call
        seq_len_kv = index_score.shape[2]
        out_dtype = call.out_dtype
        # Fast path: when every window covers the whole key axis there is nothing to mask
        # and nothing to pad. The reference's masked_fill + in-window gather + where then
        # reduce to a plain top-k, which removes two full passes over the score tensor
        # (2*B*S*kv_group*seq_len_kv*4 bytes, 4.3 GB for the b32-s2k case).
        covered = torch.all(starts == 0) & torch.all(ends >= seq_len_kv)
        if bool(covered.item()):
            batch, seq, _, groups = index_score.shape
            if groups == 1:
                # 单趟 SIMD 选择 kernel（Ascend 950 SimdVF）：全窗 + k<=64 + fp32 时可用。
                # 只在行数×行宽足够大时接（小形状 torch.topk 更快），失败一律回退。
                if batch * seq * seq_len_kv >= _SIMD_MIN_ELEMS:
                    try:
                        from tileops.kernels.ascend.attention.topk_select_simd import (
                            supports as _simd_supports,
                        )

                        if _simd_supports(call):
                            return _simd_kernel_for(call).forward(
                                index_score, starts, ends
                            )
                    except Exception:
                        pass
                # 把 kv 轴放到最后一维再 topk：CANN 在 (rows, Skv) 上的 topk 比
                # dim=2 的 (B,S,Skv,1) 快 1.5x（950 实测 6.36 vs 9.48 ms）。G==1 时
                # reshape 只是 view，不产生拷贝。
                flat = index_score.view(batch * seq, seq_len_kv)
                picked = torch.topk(flat, call.topk, dim=-1, sorted=False).indices
                # 契约输出是 (B, S, G, topk)，picked 的 [b*s][k] 展平后正好是 [b][s][0][k]
                return picked.view(batch, seq, 1, call.topk).to(out_dtype).contiguous()
            indexes = torch.topk(index_score, call.topk, dim=2, sorted=False).indices  # [B, S, topk, G]
            return indexes.permute(0, 1, 3, 2).to(out_dtype).contiguous()
        positions = torch.arange(seq_len_kv, device=index_score.device)
        valid = (positions.view(1, 1, -1, 1) >= starts[:, :, None, None]) & (
            positions.view(1, 1, -1, 1) < ends[:, :, None, None]
        )
        masked = index_score.masked_fill(~valid, float("-inf"))
        indexes = torch.topk(masked, call.topk, dim=2, sorted=False).indices  # [B, S, topk, G]
        indexes = indexes.permute(0, 1, 3, 2)
        in_window = (
            valid.expand(-1, -1, -1, index_score.shape[3])
            .permute(0, 1, 3, 2)
            .gather(-1, indexes)
        )
        padded = torch.where(
            in_window,
            indexes.to(out_dtype),
            torch.full(indexes.shape, seq_len_kv, dtype=out_dtype, device=index_score.device),
        )
        return padded.contiguous()


register_kernel_type("TopKSelectFwdOp", "ascend", AscendTopKSelectFwdKernel)

# v2 serves the wide-row / large-k shapes this file falls back to torch.topk for
# (`topk_select_simd` needs k<=64 and 2n<=65535, so `prefill-k2048` = 32768x65536 k=2048
# never reached it: 60.4 ms / MBU 9.3%).  v2 is a single-pass HBM read (bf16-domain coarse
# filter -> candidate pool -> host topk on the small pool); it registers itself under
# "ascend-v2" with preferred_over={"ascend"} and refuses every shape it does not serve, so
# small shapes keep this file's path unchanged.
from tileops.kernels.ascend.attention import topk_select_v2  # noqa: E402, F401

# ---------------------------------------------------------------------------
# 2026-12-20: v3 -- keep the candidate pool in UB and select in-kernel.
# v2 dumps PV/PI to HBM and lets the host topk+gather; that round trip is 37% of the
# prefill time.  v3 keeps the pool resident and does an exact 16-bit radix selection,
# so the arithmetic is unchanged (bit-exact on values+indices; degenerate rows fall back
# to the same full-row sort as v2).  Measured on card 5 (2026-12-20, read-flush):
#   prefill-k2048 9.065 -> 7.759 ms (MBU 62.03 -> 72.47%)
#   prefill-k1024 8.332 -> 6.753 ms (MBU 66.47 -> 82.00%)
#   decode-b1     0.0273 -> 0.0200 ms
# arithmetic-mean MBU 43.30% -> 51.57% (threshold 50%).
# Env-gated, default on; TILEOPS_TOPK_V3=0 falls back to v2.
import os as _os  # noqa: E402

_os.environ.setdefault("TILEOPS_TOPK_V3", "1")
from tileops.kernels.ascend.attention import topk_select_v3  # noqa: E402, F401

# 2026-12-20: v3b -- v3 + exact tie handling (strict/equal emit split) + bigger k1024 pool.
# v3 fell back to a host full-row sort for boundary-duplicate rows (5..21 per shape; one probe
# saw 49 rows = 1.22 ms inside the timed window).  v3b removes those fallbacks: 0 rows over
# 3 seeds x k1024/k2048, kernels 15/13 -> 5, arithmetic-mean MBU 52.02 -> 52.43%, multi-seed
# spread 1.3% -> 0.2%.  bit-exact (0 differing rows).  TILEOPS_TOPK_V3B=0 reverts.
import os as _v3b_os  # noqa: E402

_v3b_os.environ.setdefault("TILEOPS_TOPK_V3B", "1")
from tileops.kernels.ascend.attention import topk_select_v3b  # noqa: E402, F401


# 2026-12-27: v4 -- v3b + host-bracketed hi16 search + branchless single-VF lo16 search.
# v3b bracketed the k-th key as [bf16(Tp), max(pool)]; max(pool) is ~2x the k-th value, so
# the bit-radix loop ran 8 count passes at k1024 and 15 at k2048.  v4 passes a second host
# quantile (k - QK2*sigma) and searches [bf16(Tp), bf16(Tp2)] (4 / 5 passes), and replaces
# the 16 SimdVF launches + 16 scalar count read-backs of the lo16 search with one
# branchless VF (pref and the count stay in vector registers).  Rows whose counts do not
# line up (bracket miss, tie overflow) still fall back to the same host full-row sort.
# Same-window A/B/A (card 5, 5 reps, read-flush, whole op): prefill-k1024 6.678 -> 6.364 ms
# (MBU 81.65 -> 85.8%), prefill-k2048 7.635 -> 6.854 ms (MBU 72.52 -> 81.0%), nbad=0;
# decode (rows=1) stays on v3b.  TILEOPS_TOPK_V4 defaults to 0.
import os as _v4_os  # noqa: E402

_v4_os.environ.setdefault("TILEOPS_TOPK_V4", "1")
from tileops.kernels.ascend.attention import topk_select_v4  # noqa: E402, F401


# 2026-12-28: v5 -- v4 with TIE_CAP 256 -> 128.  The lo16 tie search then scans
# one bf16 vector (TIE_NPG=2 -> 1); the tie group is the number of pool elements
# in the k-th key's bf16 bin, ~40-70 on randn k1024/k2048 (>8 sigma headroom).
# Wider (degenerate duplicate) rows keep the v4 fallback: okv=0 -> the same
# per-row host full-row sort.  All count checks of v4 are unchanged.
# Same-window A/B/A (card 4, 5 reps, read-flush, whole op, routed=v5 vs v4):
#   prefill-k1024 6.397 -> 6.339 ms, prefill-k2048 6.883 -> 6.835 ms, nbad=0.
# TILEOPS_TOPK_V5 defaults to 1 here (module alone defaults to 0).
import os as _v5_os  # noqa: E402

_v5_os.environ.setdefault("TILEOPS_TOPK_V5", "1")
from tileops.kernels.ascend.attention import topk_select_v5  # noqa: E402, F401


# 2026-12-28: v6 -- v5 with the stage-6 full-pool re-scan folded into stages 4/5.
# stage 4 emits the "hi > thr" indices to obuf[0:gtc) and the tie indices to the
# aligned tail obuf[k:k+tie_n) with ONE vscatter (address picked by vsel) and
# still scatters the tie lo16 keys to tie[]; one stage-5 VF then runs the
# branchless lo16 search, emits the tie winners (lo > lo_thr, then the first
# needeq lo == lo_thr) from the obuf tail into obuf[gtc:k), and widens
# obuf -> outb.  The old stage-6 NPG-vector pool re-scan and its two scatters
# per vector are gone; checks got stricter (C in [k,pc], rc in [1,tie_n],
# needeq in [1,count_eq], count_eq_taken == needeq, sv is the rc-th tie key,
# gtc + count_gt + count_eq_taken == k).  Any mismatch still sets okv=0 and
# the row takes the unchanged per-row host full-row sort.  T.Pipelined
# streaming loop and decode (v3b) untouched.
# Same-window A/B/A (card 4, 5 reps, read-flush, whole op, routed=v6 vs v5):
#   prefill-k1024 6.333 -> 6.261 ms, prefill-k2048 6.795 -> 6.664 ms, nbad=0.
# TILEOPS_TOPK_V6 defaults to 1 here (module alone defaults to 0).
import os as _v6_os  # noqa: E402

_v6_os.environ.setdefault("TILEOPS_TOPK_V6", "1")
from tileops.kernels.ascend.attention import topk_select_v6  # noqa: E402, F401


# 2026-12-29: v7 -- v6 with two selection micro-opts (stage3 count loop 4-way
# accumulator unroll; stage5 lo16 search hoisted tie load + peeled bit15 and no
# per-vector accumulator add).  Checks, fallback, streaming loop and decode are
# unchanged from v6.  Same-window probe (card 5, kernel-only): prefill-k1024
# 6.235 -> 6.227/6.215 ms, prefill-k2048 6.639 -> 6.625/6.567 ms.
# TILEOPS_TOPK_V7 defaults to 1 here (module alone defaults to 0).
import os as _v7_os  # noqa: E402

_v7_os.environ.setdefault("TILEOPS_TOPK_V7", "1")
from tileops.kernels.ascend.attention import topk_select_v7  # noqa: E402, F401
