"""Philox token draws using chunk sums and a bounded local prefix scan."""

import functools
from typing import ClassVar

import tilelang
import tilelang.ascend.language as T
import torch

from tileops._kernels.ascend.sampling.chain_prepare import _prepare_parallel
from tileops._kernels.ascend.sampling.draw_reduce import (
    _draw_fast,
    _draw_tile,
    _sum_pair,
    _sum_pair_to,
    _weights_tile,
)
from tileops._kernels.kernel_base import Kernel
from tileops._kernels.sampling.call_spec import (
    ChainSpeculativeSamplingFwdInterface,
    SamplingFromProbsFwdInterface,
)
from tileops.backend._registry import register_kernel_type

__all__ = ["AscendChainSpeculativeSamplingKernel", "AscendSamplingFromProbsKernel"]


@functools.lru_cache(maxsize=1)
def _vector_cores():
    """Blocks these vector kernels may occupy: one per vector core."""
    try:
        props = torch.npu.get_device_properties(torch.npu.current_device())
        return max(1, int(getattr(props, "vector_core_num", 0)) or 64)
    except Exception:  # CPU-only import or no torch_npu
        return 64


@T.macro
def _uniform(seed, offset, row, draw, result):
    c0 = T.alloc_var("uint32", init=T.cast(draw, "uint32"))
    c1 = T.alloc_var("uint32", init=T.cast(row, "uint32"))
    c2 = T.alloc_var("uint32", init=T.cast(offset, "uint32"))
    c3 = T.alloc_var("uint32", init=T.cast(T.cast(offset, "uint64") >> 32, "uint32"))
    k0 = T.alloc_var("uint32", init=T.cast(seed, "uint32"))
    k1 = T.alloc_var("uint32", init=T.cast(T.cast(seed, "uint64") >> 32, "uint32"))
    for _step in T.serial(10):
        a = T.cast(c0, "uint64") * T.uint64(0xD2511F53)
        b = T.cast(c2, "uint64") * T.uint64(0xCD9E8D57)
        t0 = T.cast(b >> 32, "uint32") ^ c1 ^ k0
        t2 = T.cast(a >> 32, "uint32") ^ c3 ^ k1
        c0 = t0
        c1 = T.cast(b, "uint32")
        c2 = t2
        c3 = T.cast(a, "uint32")
        k0 = k0 + T.uint32(0x9E3779B9)
        k1 = k1 + T.uint32(0xBB67AE85)
    result[0] = T.cast(c0 >> 8, "float32") * T.float32(2.0**-24)


@functools.lru_cache(maxsize=256)
def _prepare(batch, vocab, drafts, cores):
    blocks = min(batch, cores)

    @T.prim_func
    def main(
        D: T.Tensor((batch, max(1, drafts), vocab), "float32"),
        I: T.Tensor((batch, max(1, drafts)), "int32"),
        Q: T.Tensor((batch, drafts + 1, vocab), "float32"),
        S: T.Tensor((1,), "int64"),
        O: T.Tensor((1,), "int64"),
        A: T.Tensor((batch,), "int32"),
        U: T.Tensor((batch,), "float32"),
    ):
        with T.Kernel(blocks) as bx:
            seed = T.alloc_shared((1,), "int64")
            offset = T.alloc_shared((1,), "int64")
            uniform = T.alloc_shared((8,), "float32")
            accepted = T.alloc_shared((8,), "int32")
            token = T.alloc_shared((8,), "int32")
            dp = T.alloc_shared((8,), "float32")
            qp = T.alloc_shared((8,), "float32")
            T.copy(S, seed)
            T.copy(O, offset)
            for r in T.serial(T.ceildiv(batch, blocks)):
                row = r * blocks + bx
                if row < batch:
                    count = T.alloc_var("int32", init=0)
                    if drafts > 0:
                        for j in T.serial(drafts):
                            if count == j:
                                _uniform(seed[0], offset[0], row, j, uniform)
                                T.copy(I[row, j : j + 1], token[:1])
                                idx = token[0]
                                T.copy(D[row, j, idx : idx + 1], dp[:1])
                                T.copy(Q[row, j, idx : idx + 1], qp[:1])
                                if uniform[0] * dp[0] < qp[0]:
                                    count = count + 1
                    _uniform(seed[0], offset[0], row, drafts, uniform)
                    accepted[0] = count
                    T.copy(accepted[:1], A[row : row + 1])
                    T.copy(uniform[:1], U[row : row + 1])

    return tilelang.compile(main, target="ascend", out_idx=[5, 6])


@functools.lru_cache(maxsize=256)
def _parts_simple(batch, vocab, cores, stages=3):
    """Chunk sums when there are no draft ids: 64 KB DMA jobs, two accumulator chains.

    Two independent chains over the two 8192-wide chunks of a 16384-wide job
    hide the loop-carried ``vadd`` latency, and the wider job halves the DMA
    count; both together lift the read rate from ~2.5 to ~3.6 TB/s.  The two
    chunk totals leave through one dual-source store (``vst2`` writes lane 0 of
    each vector at offsets 0 and 1), which avoids the multiple-scalar-``vsts``
    507035 trap.  ``W`` is padded to an even chunk count so the tail job can
    always write two entries.
    """
    chunk = 8192
    chunks = (vocab + chunk - 1) // chunk
    jobs_per_row = (chunks + 1) // 2
    wcols = jobs_per_row * 2
    jobs = batch * jobs_per_row
    blocks = min(jobs, cores)
    width = 2 * chunk

    @T.prim_func
    def main(
        Q: T.Tensor((batch, 1, vocab), "float32"),
        W: T.Tensor((batch, wcols), "float32"),
    ):
        with T.Kernel(blocks) as bx:
            x = T.alloc_shared((width,), "float32")
            out = T.alloc_shared((128,), "float32")
            T.annotate_buffer_versions({x: stages, out: stages})
            for r in T.Pipelined(T.ceildiv(jobs, blocks), num_stages=stages):
                job = r * blocks + bx
                if job < jobs:
                    row = job // jobs_per_row
                    part = job % jobs_per_row
                    begin = part * width
                    count = T.min(width, vocab - begin)
                    T.copy(Q[row, 0, begin : begin + count], x[:count])
                    _sum_pair(x, out, T.min(count, chunk), T.max(count - chunk, 0))
                    T.copy(out[:2], W[row, 2 * part : 2 * part + 2])

    return tilelang.compile(main, target="ascend", out_idx=[1])


# Shared-memory budget for the fused kernel's per-job sum/sub-sum slots: each
# job uses two 64-lane packs (128 floats), and the 3-stage input buffer takes
# 192 KB of the ~256 KB UB, so 40 jobs (~20 KB) leave room for the 512-element
# selected-chunk buffer and the draw scratch.
_FUSED_JOB_BUDGET = 40


@functools.lru_cache(maxsize=256)
def _fused_simple(batch, vocab, cores, stages=3):
    """One launch: each block sums its own rows, then draws them.

    The block reads each row's chunks in a single flat 3-stage pipeline over
    all rows assigned to it (no per-row pipeline fill/drain), keeps the chunk
    totals and 512-lane sub-sums in UB, then selects the chunk and the 512
    sub-block and runs the bounded scan on only those 512 elements.  Compared
    with ``_parts_simple`` + ``_select`` this removes one kernel launch, the
    global-memory sums round trip, and most of the chunk rescan.  Only
    dispatched when the block's rows fit the UB budget and the row-to-block
    balance is favourable (see ``_DrawKernel.__init__``).
    """
    chunk = 8192
    subw = 512
    chunks = (vocab + chunk - 1) // chunk
    jobs_per_row = (chunks + 1) // 2
    blocks = min(batch, cores)
    max_rows = (batch + blocks - 1) // blocks
    jobs = max_rows * jobs_per_row
    width = 2 * chunk

    @T.prim_func
    def main(
        Q: T.Tensor((batch, 1, vocab), "float32"),
        S: T.Tensor((1,), "int64"),
        O: T.Tensor((1,), "int64"),
        Y: T.Tensor((batch, 1), "int32"),
    ):
        with T.Kernel(blocks) as bx:
            seed = T.alloc_shared((1,), "int64")
            offset = T.alloc_shared((1,), "int64")
            x = T.alloc_shared((width,), "float32")
            sums_ub = T.alloc_shared((jobs * 128,), "float32")
            xs = T.alloc_shared((1, subw), "float32")
            u = T.alloc_shared((8,), "float32")
            result = T.alloc_shared((8,), "int32")
            selected = T.alloc_shared((8,), "int32")
            bridge_i = T.alloc_shared((64,), "int32")
            bridge_i2 = T.alloc_shared((64,), "int32")
            bridge_f = T.alloc_shared((64,), "float32")
            T.copy(S, seed)
            T.copy(O, offset)
            T.annotate_buffer_versions({x: stages})
            for j in T.Pipelined(jobs, num_stages=stages):
                r = j // jobs_per_row
                part = j % jobs_per_row
                row = r * blocks + bx
                if row < batch:
                    begin = part * width
                    count = T.min(width, vocab - begin)
                    T.copy(Q[row, 0, begin : begin + count], x[:count])
                    _sum_pair_to(
                        x, sums_ub, j * 128,
                        T.min(count, chunk), T.max(count - chunk, 0),
                    )
            for r in T.serial(max_rows):
                row = r * blocks + bx
                if row < batch:
                    _uniform(seed[0], offset[0], row, 0, u)
                    total = T.alloc_var("float32", init=0)
                    last_nonzero = T.alloc_var("int32", init=0)
                    for j in T.serial(chunks):
                        s = sums_ub[
                            (r * jobs_per_row + j // 2) * 128 + (j % 2) * 64 + 16
                        ]
                        total = total + s
                        if s > 0:
                            last_nonzero = j
                    point = T.alloc_var("float32", init=u[0] * total)
                    chosen = T.alloc_var("int32", init=0)
                    for j in T.serial(chunks):
                        s = sums_ub[
                            (r * jobs_per_row + j // 2) * 128 + (j % 2) * 64 + 16
                        ]
                        if chosen == j and j < chunks - 1 and point >= s:
                            point = point - s
                            chosen = chosen + 1
                    chosen_sum = sums_ub[
                        (r * jobs_per_row + chosen // 2) * 128
                        + (chosen % 2) * 64 + 16
                    ]
                    if chosen_sum <= 0:
                        chosen = last_nonzero
                        point = T.infinity("float32")
                    base = (
                        (r * jobs_per_row + chosen // 2) * 128
                        + (chosen % 2) * 64
                    )
                    sub_last = T.alloc_var("int32", init=0)
                    for j in T.serial(16):
                        if sums_ub[base + j] > 0:
                            sub_last = j
                    sub_chosen = T.alloc_var("int32", init=0)
                    sub_point = T.alloc_var("float32", init=point)
                    for j in T.serial(16):
                        if (
                            sub_chosen == j
                            and j < 15
                            and sub_point >= sums_ub[base + j]
                        ):
                            sub_point = sub_point - sums_ub[base + j]
                            sub_chosen = sub_chosen + 1
                    if sums_ub[base + sub_chosen] <= 0:
                        sub_chosen = sub_last
                        sub_point = T.infinity("float32")
                    begin = chosen * chunk + sub_chosen * subw
                    count = T.max(0, T.min(subw, vocab - begin))
                    T.copy(Q[row, 0, begin : begin + count], xs[0, :count])
                    _draw_fast(
                        xs, selected, count, sub_point, begin,
                        bridge_i, bridge_i2, bridge_f,
                    )
                    result[0] = selected[0]
                    T.copy(result[:1], Y[row, :])

    return tilelang.compile(main, target="ascend", out_idx=[3])


@functools.lru_cache(maxsize=256)
def _parts(batch, vocab, drafts, width, cores):
    chunks = (vocab + width - 1) // width
    jobs = batch * chunks
    blocks = min(jobs, cores)

    @T.prim_func
    def main(
        D: T.Tensor((batch, max(1, drafts), vocab), "float32"),
        Q: T.Tensor((batch, drafts + 1, vocab), "float32"),
        A: T.Tensor((batch,), "int32"),
        W: T.Tensor((batch, chunks), "float32"),
    ):
        with T.Kernel(blocks) as bx:
            x = T.alloc_shared((width,), "float32")
            d = T.alloc_shared((width,), "float32")
            a = T.alloc_shared((8,), "int32")
            out = T.alloc_shared((8,), "float32")
            # Two versions let the next chunk's DMA overlap this chunk's SIMD sum.
            T.annotate_buffer_versions({x: 2, d: 2, out: 2})
            for r in T.Pipelined(T.ceildiv(jobs, blocks), num_stages=2):
                job = r * blocks + bx
                if job < jobs:
                    row = job // chunks
                    part = job % chunks
                    begin = part * width
                    count = T.min(width, vocab - begin)
                    if drafts > 0:
                        T.copy(A[row : row + 1], a[:1])
                    else:
                        a[0] = 0
                    stop = a[0]
                    T.copy(Q[row, stop, begin : begin + count], x[:count])
                    if drafts > 0:
                        if stop < drafts:
                            T.copy(D[row, stop, begin : begin + count], d[:count])
                            _weights_tile(x, d, out, count, True)
                        else:
                            _weights_tile(x, d, out, count, False)
                    else:
                        _weights_tile(x, d, out, count, False)
                    T.copy(out[:1], W[row, part : part + 1])

    return tilelang.compile(main, target="ascend", out_idx=[3])


@functools.lru_cache(maxsize=256)
def _select(batch, vocab, drafts, width, cores, wcols):
    chunks = (vocab + width - 1) // width
    padded = max(64, tilelang.next_power_of_2(chunks))
    blocks = min(batch, cores)

    @T.prim_func
    def main(
        D: T.Tensor((batch, max(1, drafts), vocab), "float32"),
        I: T.Tensor((batch, max(1, drafts)), "int32"),
        Q: T.Tensor((batch, drafts + 1, vocab), "float32"),
        A: T.Tensor((batch,), "int32"),
        U: T.Tensor((batch,), "float32"),
        W: T.Tensor((batch, wcols), "float32"),
        S: T.Tensor((1,), "int64"),
        O: T.Tensor((1,), "int64"),
        Y: T.Tensor((batch, drafts + 1), "int32"),
    ):
        with T.Kernel(blocks) as bx:
            seed = T.alloc_shared((1,), "int64")
            offset = T.alloc_shared((1,), "int64")
            if drafts == 0:
                T.copy(S, seed)
                T.copy(O, offset)
            sums = T.alloc_shared((padded,), "float32")
            x = T.alloc_shared((1, width), "float32")
            d = T.alloc_shared((width,), "float32")
            a = T.alloc_shared((8,), "int32")
            u = T.alloc_shared((8,), "float32")
            result = T.alloc_shared((max(8, drafts + 1),), "int32")
            selected = T.alloc_shared((8,), "int32")
            # Scalar bridge for the two-pass draw: chosen block, last weighted
            # block, and the running total in front of the chosen block.
            bridge_i = T.alloc_shared((64,), "int32")
            bridge_i2 = T.alloc_shared((64,), "int32")
            bridge_f = T.alloc_shared((64,), "float32")
            ids = T.alloc_shared((max(8, drafts),), "int32")
            for r in T.serial(T.ceildiv(batch, blocks)):
                row = r * blocks + bx
                if row < batch:
                    if drafts > 0:
                        T.copy(A[row : row + 1], a[:1])
                        T.copy(U[row : row + 1], u[:1])
                    else:
                        a[0] = 0
                        _uniform(seed[0], offset[0], row, 0, u)
                    T.copy(W[row, :chunks], sums[:chunks])
                    total = T.alloc_var("float32", init=0)
                    last_nonzero = T.alloc_var("int32", init=0)
                    for j in T.serial(chunks):
                        total = total + sums[j]
                        if sums[j] > 0:
                            last_nonzero = j
                    point = T.alloc_var("float32", init=u[0] * total)
                    chosen = T.alloc_var("int32", init=0)
                    for j in T.serial(chunks):
                        if chosen == j and j < chunks - 1 and point >= sums[j]:
                            point = point - sums[j]
                            chosen = chosen + 1
                    if sums[chosen] <= 0:
                        # Roundoff near the total can pass the last nonzero chunk.
                        chosen = last_nonzero
                        point = T.infinity("float32")
                    begin = chosen * width
                    count = T.min(width, vocab - begin)
                    stop = a[0]
                    T.copy(Q[row, stop, begin : begin + count], x[0, :count])
                    if drafts > 0:
                        if stop < drafts:
                            T.copy(D[row, stop, begin : begin + count], d[:count])
                            _draw_tile(
                                x, d, selected, count, point, begin, True,
                                bridge_i, bridge_i2, bridge_f,
                            )
                        else:
                            _draw_fast(
                                x, selected, count, point, begin,
                                bridge_i, bridge_i2, bridge_f,
                            )
                    else:
                        _draw_fast(
                            x, selected, count, point, begin,
                            bridge_i, bridge_i2, bridge_f,
                        )
                    if drafts > 0:
                        T.copy(I[row, :], ids[:drafts])
                        for j in T.serial(drafts + 1):
                            if j < stop:
                                result[j] = ids[j]
                            elif j == stop:
                                result[j] = selected[0]
                            else:
                                result[j] = -1
                    else:
                        result[0] = selected[0]
                    T.copy(result[: drafts + 1], Y[row, :])

    return tilelang.compile(main, target="ascend", out_idx=[8])


def _fast_launch(kernel, device):
    """Return a callable that runs *kernel*'s single-output executable directly.

    The JIT adapter's per-call Python wrapper checks the argument count and
    re-picks an allocator anchor on every launch (~1-2 us of host time each).
    Small-batch draws are host-dispatch bound, and the TVM-FFI stub still
    validates buffer shapes and dtypes.  Falls back to *kernel* itself when the
    adapter internals are unavailable or the kernel has several outputs (where
    the adapter converts the result to a list).
    """
    adapter = getattr(kernel, "adapter", None)
    get_executable = getattr(adapter, "_get_executable", None)
    result_idx = getattr(adapter, "result_idx", None)
    if get_executable is None or result_idx is None or len(result_idx) != 1:
        return kernel
    try:
        exe = get_executable()
        prepare = getattr(adapter, "_prepare_torch_device", None)
        if prepare is not None:
            prepare(device)
    except Exception:  # pragma: no cover - adapter does not expose the hook
        return kernel

    def launch(*args):
        return exe(*args, args[0])

    return launch


class _DrawKernel(Kernel):
    devices: ClassVar[frozenset[str]] = frozenset({"npu"})

    @classmethod
    def refusal(cls, call):
        if call.batch * (call.num_draft + 1) * call.vocab > 2**31 - 1:
            return "probability offsets require B * (N + 1) * V <= 2**31 - 1"
        if call.batch and (call.num_draft > 8192 or call.vocab > 2**26):
            return "unified-buffer scratch requires N <= 8192 and V <= 2**26"
        return None

    @classmethod
    def entry_for(cls, call):
        return call, lambda: cls(call)

    def __init__(self, call):
        super().__init__(device_index=call.device.index)
        self.call = call
        self._fused_call = None
        if call.batch:
            width = min(8192, max(64, tilelang.next_power_of_2(call.vocab)))
            cores = _vector_cores()
            chunks = (call.vocab + width - 1) // width
            jobs_per_row = (chunks + 1) // 2
            # The two-chain 64 KB-job `parts` needs enough jobs to fill the
            # grid; tiny batches keep the single-chunk path.
            simple = not call.num_draft and call.batch * jobs_per_row >= cores
            fused = False
            if not call.num_draft:
                blocks_f = min(call.batch, cores)
                max_rows = (call.batch + blocks_f - 1) // blocks_f
                fused_jobs = max_rows * jobs_per_row
                parts_blocks = min(call.batch * jobs_per_row, cores)
                parts_max = (
                    call.batch * jobs_per_row + parts_blocks - 1
                ) // parts_blocks
                small = call.batch * call.vocab * 4 <= 2 * 1024 * 1024
                # Fusing removes one launch and the global sums round trip, but
                # gives each block whole rows instead of balanced chunk jobs;
                # use it when rows fit in UB and the block's extra row work is
                # bounded (or the whole row is small enough that launch
                # overhead dominates).
                fused = fused_jobs <= _FUSED_JOB_BUDGET and (
                    small or fused_jobs * 10 <= parts_max * 17
                )
            if call.num_draft:
                prepare = _prepare_parallel if call.num_draft <= 1024 else _prepare
                self.prepare = (
                    prepare(call.batch, call.vocab, call.num_draft)
                    if prepare is _prepare_parallel
                    else prepare(call.batch, call.vocab, call.num_draft, cores)
                )
            self._simple = simple
            if fused:
                self._fused_call = _fast_launch(
                    _fused_simple(call.batch, call.vocab, cores), call.device
                )
            else:
                if simple:
                    self.parts = _parts_simple(call.batch, call.vocab, cores)
                    self.wcols = jobs_per_row * 2
                else:
                    self.parts = _parts(
                        call.batch, call.vocab, call.num_draft, width, cores
                    )
                    self.wcols = chunks
                self.select = _select(
                    call.batch, call.vocab, call.num_draft, width, cores, self.wcols
                )
                self._parts_call = _fast_launch(self.parts, call.device)
                self._select_call = _fast_launch(self.select, call.device)
        self._dummy = None

    def _run(self, draft, ids, target, seed, offset):
        """Speculative path (drafts > 0): prepare accepts, then parts/select."""
        accepted, uniform = self.prepare(draft, ids, target, seed, offset)
        sums = self._parts_call(draft, target, accepted)
        result = self._select_call(
            draft, ids, target, accepted, uniform, sums, seed, offset
        )
        return result, accepted


class AscendSamplingFromProbsKernel(_DrawKernel, SamplingFromProbsFwdInterface):
    def forward(self, probs, seed, offset):
        batch = self.call.batch
        if not batch:
            return torch.empty((0,), device=probs.device, dtype=torch.int32)
        rows = probs.view(batch, 1, self.call.vocab)
        if self._fused_call is not None:
            return self._fused_call(rows, seed, offset).view(batch)
        if self._dummy is None:
            self._dummy = torch.empty(
                (batch, 1), device=probs.device, dtype=torch.int32
            )
            self._accepted = torch.empty(
                (batch,), device=probs.device, dtype=torch.int32
            )
            self._uniform = torch.empty(
                (batch,), device=probs.device, dtype=torch.float32
            )
        if self._simple:
            sums = self._parts_call(rows)
        else:
            sums = self._parts_call(rows, rows, self._accepted)
        return self._select_call(
            rows, self._dummy, rows, self._accepted, self._uniform, sums, seed, offset
        ).view(batch)


class AscendChainSpeculativeSamplingKernel(_DrawKernel, ChainSpeculativeSamplingFwdInterface):
    def forward(self, draft_probs, draft_token_ids, target_probs, seed, offset):
        if not self.call.batch:
            return torch.empty(
                (0, self.call.num_draft + 1), device=target_probs.device, dtype=torch.int32
            ), torch.empty((0,), device=target_probs.device, dtype=torch.int32)
        return self._run(draft_probs, draft_token_ids, target_probs, seed, offset)


register_kernel_type("SamplingFromProbsFwdOp", "ascend", AscendSamplingFromProbsKernel)
register_kernel_type(
    "ChainSpeculativeSamplingFwdOp", "ascend", AscendChainSpeculativeSamplingKernel
)
