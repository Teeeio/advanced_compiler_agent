"""Ascend Gated Linear Attention (GLA) inference forward.

Thin adapter over the tuned five-launch prefill pipeline in ``gla_fwd_kernel.py``.  The
interface and ``GLACall`` are the delivery repo's; the arithmetic is the task artifact's.
The pipeline is one equal-length prefill call, run as five launches in this order: the
in-chunk gate cumsum, each 1024-token partition's state and decay summary, the affine scan
over partitions, the gate-scaled causal intra-chunk product, and each partition replayed
from its state.
"""

import functools
from typing import ClassVar, Optional

import torch

from tileops.backend import register_kernel_type
from tileops.kernels.ascend.linear_attention.gla_fwd_kernel import (
    _pipeline,
    k6_gla_decode_kernel,
    k6_gla_decode_kernel_into,
    run_pipeline,
    run_pipeline_into,
)
from tileops.kernels.kernel_base import Kernel
from tileops.kernels.linear_attention.gla.call_spec import GLACall, GLAFwdInterface

__all__ = ["AscendGLAFwdKernel"]

# The pipeline's fixed decomposition: 64-token chunks and 16-chunk (1024-token) partitions.
_CHUNK = 64
_PARTITION_CHUNKS = 16
_PARTITION_TOKENS = _CHUNK * _PARTITION_CHUNKS
_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16)


@functools.lru_cache(maxsize=32)
def _compiled_pipeline(
    batch: int,
    seq_len: int,
    heads: int,
    dim_k: int,
    dim_v: int,
    dtype: torch.dtype,
    scale: float,
    has_initial_state: bool,
    partition_chunks: int,
    direct_out: bool = False,
) -> tuple:
    """Build (once) the five compiled launches for one call shape and dtype."""
    build = _pipeline(dtype, scale, has_initial_state, partition_chunks=partition_chunks,
                      direct_out=direct_out)
    return build(batch, seq_len, heads, dim_k, dim_v)


@functools.lru_cache(maxsize=32)
def _compiled_decode(
    batch: int,
    heads: int,
    dim_k: int,
    dim_v: int,
    dtype: torch.dtype,
    scale: float,
    has_initial_state: bool,
):
    """Build (once) the one-token decode launch for one call shape and dtype."""
    return k6_gla_decode_kernel(
        batch, heads, dim_k, dim_v, scale,
        {torch.float16: "float16", torch.bfloat16: "bfloat16"}[dtype],
        has_initial_state=has_initial_state,
    )


@functools.lru_cache(maxsize=32)
def _compiled_decode_into(
    batch: int,
    heads: int,
    dim_k: int,
    dim_v: int,
    dtype: torch.dtype,
    scale: float,
    has_initial_state: bool,
):
    """Build (once) the one-token decode launch writing into caller buffers."""
    return k6_gla_decode_kernel_into(
        batch, heads, dim_k, dim_v, scale,
        {torch.float16: "float16", torch.bfloat16: "bfloat16"}[dtype],
        has_initial_state=has_initial_state,
    )


def _plan_seq(seq_len: int, batch: int, heads: int, dim_k: int, dim_v: int) -> tuple[int, int]:
    """Pick ``(padded_seq_len, partition_chunks)`` at 64-token chunk granularity.

    Padding is chunk granular instead of 1024-token granular, so a short row runs over
    its own chunk count (S=257 -> 5 chunks = 320 tokens; S=1 -> 1 chunk = 64 tokens) and
    an aligned row still pads to a whole partition multiple.  The partition count is
    chosen by the per-block critical path of the three launches that depend on it:
    the summary launch walks ``partition_chunks`` chunks per task over
    ``ceil(tasks / 28)`` waves, the scan launch folds ``num_partitions`` serially, and
    the replay launch walks ``ceil(tasks / 28) * group`` chunks.  The shape-dependent
    per-chunk costs (summary ~ (K+V)/128, replay ~ 3 us, scan ~ 1.5 (K+V)/128 per
    partition) are the ones the r7 per-launch measurements show.
    """
    nch = max(1, -(-int(seq_len) // _CHUNK))
    cs = 1.96 * ((dim_k + dim_v) / 128.0)
    cr = 3.0
    cscan = 1.5 * ((dim_k + dim_v) / 128.0)
    kb_max = max((b for b in (128, 64, 32, 16) if dim_k % b == 0 and b * dim_v <= 8192),
                 default=16)
    feas = [b for b in (128, 64, 32, 16)
            if dim_k % b == 0 and b <= kb_max and batch * heads * (dim_k // b) >= 32]
    k_block4 = max(feas) if feas else 16
    tasks4 = batch * heads * (dim_k // k_block4)
    tpc4 = (tasks4 + 55) // 56
    cands = [16, 8, 4, 2, 1]
    if nch < 16 and nch not in cands:
        cands.append(nch)
    best = None
    for pc in cands:
        nch_p = nch + (-nch) % pc
        npart = nch_p // pc
        tasks3 = batch * npart * heads
        nv = 1
        while tasks3 * 2 <= 28 and dim_v // (nv * 2) >= 32:
            nv *= 2
            tasks3 *= 2
        s_waves = (tasks3 + 27) // 28
        nv2 = dim_v // 64
        chunk_heads = batch * heads * nch_p * nv2
        group = 1
        while (group * 2 <= pc and pc % (group * 2) == 0
               and chunk_heads // (2 * group) >= 4 * 56):
            group *= 2
        ngroups = nch_p // group
        r_tasks = batch * heads * ngroups * nv2
        r_waves = (r_tasks + 27) // 28
        score = (cs * s_waves * pc + cscan * tpc4 * (1 + npart)
                 + cr * r_waves * group)
        if best is None or score < best[0]:
            best = (score, nch_p * _CHUNK, pc)
    return best[1], best[2]


class AscendGLAFwdKernel(Kernel, GLAFwdInterface):
    """GLA inference forward: chunked prefill pipeline, one-step decode, packed varlen."""

    devices: ClassVar[frozenset[str]] = frozenset({"npu"})
    supported_archs = None

    @classmethod
    def refusal(cls, call: GLACall) -> Optional[str]:
        if call.dtype not in _SUPPORTED_DTYPES:
            return f"requires float16 or bfloat16, got {call.dtype}"
        if call.batch <= 0 or call.seq_len <= 0 or call.heads <= 0:
            return "requires positive batch, sequence and head counts"
        if call.varlen and call.batch != 1:
            return f"packed varlen requires batch == 1, got {call.batch}"
        if call.dim_k != call.dim_v or call.dim_k not in (64, 128):
            return f"requires K = V in (64, 128), got {call.dim_k} and {call.dim_v}"
        return super().refusal(call)

    def __init__(self, call: GLACall) -> None:
        reason = self.refusal(call)
        if reason is not None:
            raise ValueError(reason)
        super().__init__(device_index=call.device.index if call.device is not None else None)
        self.call = call
        self.dtype = call.dtype
        # A non-positive scale means ``dim_k ** -0.5``, as the op documents.
        self.scale = call.scale if call.scale > 0 else call.dim_k**-0.5
        self._pad_cache: dict = {}
        self._build = None
        self._decode = None
        self._is_decode = (call.seq_len == 1) and not call.varlen
        if self._is_decode:
            self._decode = _compiled_decode(
                call.batch, call.heads, call.dim_k, call.dim_v,
                call.dtype, self.scale, call.has_initial_state,
            )
        elif not call.varlen:
            self.padded_seq_len, self.partition_chunks = _plan_seq(
                call.seq_len, call.batch, call.heads, call.dim_k, call.dim_v,
            )
            self._build = _compiled_pipeline(
                call.batch, call.seq_len, call.heads, call.dim_k, call.dim_v,
                call.dtype, self.scale, call.has_initial_state, self.partition_chunks,
            )

    def _pad(self, tensor: torch.Tensor, slot: str, padded_len: int, seq_len: int) -> torch.Tensor:
        """The call's tensor in a zero-padded row of *padded_len* tokens (cached)."""
        key = (slot, tuple(tensor.shape), tensor.dtype, tensor.device)
        buffer = self._pad_cache.get(key)
        if buffer is None:
            shape = (tensor.shape[0], padded_len, *tensor.shape[2:])
            buffer = tensor.new_zeros(shape)
            self._pad_cache[key] = buffer
        buffer[:, :seq_len].copy_(tensor)
        return buffer

    def _forward_varlen(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        initial_state: Optional[torch.Tensor],
        cu_seqlens: Optional[torch.Tensor],
        cu_seqlens_cpu: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if cu_seqlens is None and cu_seqlens_cpu is None:
            raise ValueError("packed varlen requires cu_seqlens or cu_seqlens_cpu")
        cu = cu_seqlens_cpu if cu_seqlens_cpu is not None else cu_seqlens
        cu_list = cu.detach().to("cpu").to(torch.int64).tolist()
        if len(cu_list) < 2 or cu_list[0] != 0 or any(
            cu_list[i + 1] < cu_list[i] for i in range(len(cu_list) - 1)
        ):
            raise ValueError(f"invalid cu_seqlens offsets: {cu_list[:8]}")
        seq_lens = [cu_list[i + 1] - cu_list[i] for i in range(len(cu_list) - 1)]
        batch, seq_len, heads, dim_k = q.shape
        dim_v = v.shape[-1]
        if batch != 1:
            raise ValueError(f"packed varlen requires batch == 1, got {batch}")
        if sum(seq_lens) != seq_len:
            raise ValueError(
                f"cu_seqlens covers {sum(seq_lens)} tokens but the call has {seq_len}"
            )
        nseq = len(seq_lens)
        has_state = initial_state is not None
        if has_state and initial_state.shape[0] != nseq:
            raise ValueError(
                f"initial_state has {initial_state.shape[0]} sequences, cu_seqlens has {nseq}"
            )
        # Fast path: every sequence is the same chunk-aligned length -> the packed tensor
        # is already the batched padded input (no copies at all).
        if (nseq > 0 and len(set(seq_lens)) == 1 and seq_lens[0] > 0
                and seq_lens[0] % _CHUNK == 0):
            ln = seq_lens[0]
            pad_len, pc = _plan_seq(ln, nseq, heads, dim_k, dim_v)
            if pad_len == ln:
                tq = q.reshape(nseq, ln, heads, dim_k)
                tk = k.reshape(nseq, ln, heads, dim_k)
                tv = v.reshape(nseq, ln, heads, dim_v)
                tg = g.reshape(nseq, ln, heads, dim_k)
                build = _compiled_pipeline(
                    nseq, ln, heads, dim_k, dim_v, q.dtype, self.scale, has_state, pc,
                )
                o_g, fs_g = run_pipeline(build, tq, tk, tv, tg, initial_state)
                return o_g.reshape(1, nseq * ln, heads, dim_v), fs_g
        o = torch.empty_like(v)
        final_state = torch.empty((nseq, heads, dim_k, dim_v), dtype=torch.float32,
                                  device=q.device)
        groups: dict[int, list[tuple[int, int, int]]] = {}
        offset = 0
        for idx, ln in enumerate(seq_lens):
            if ln == 0:
                if has_state:
                    final_state[idx].copy_(initial_state[idx])
                else:
                    final_state[idx].zero_()
            elif ln == 1:
                # A one-token sequence is a single decode step: write it straight into the
                # packed output and final_state slots with the SimdVF decode launch, so the
                # short-sequence group never pays the chunk-pipeline launch fan-out.
                st_g = initial_state[idx:idx + 1] if has_state else torch.empty(
                    1, dtype=torch.float32, device=q.device)
                dec_fn = _compiled_decode_into(
                    1, heads, dim_k, dim_v, q.dtype, self.scale, has_state)
                dec_fn(q[:, offset:offset + 1], k[:, offset:offset + 1],
                       v[:, offset:offset + 1], g[:, offset:offset + 1], st_g,
                       o[:, offset:offset + 1], final_state[idx:idx + 1])
            else:
                groups.setdefault(-(-ln // _CHUNK), []).append((idx, offset, ln))
            offset += ln
        for nch in sorted(groups):
            rows = groups[nch]
            bg = len(rows)
            lens = tuple(ln for _, _, ln in rows)
            if bg == 1:
                idx, start, ln = rows[0]
                _, pc0 = _plan_seq(ln, 1, heads, dim_k, dim_v)
                state_g = initial_state[idx:idx + 1] if has_state else None
                build = _compiled_pipeline(
                    1, ln, heads, dim_k, dim_v, q.dtype, self.scale, has_state, pc0,
                    direct_out=True,
                )
                run_pipeline_into(
                    build, q[:, start:start + ln], k[:, start:start + ln],
                    v[:, start:start + ln], g[:, start:start + ln], state_g,
                    o[:, start:start + ln], final_state[idx:idx + 1],
                )
                continue
            pad_len, pc = _plan_seq(nch * _CHUNK, bg, heads, dim_k, dim_v)
            key = ("varlen", bg, pad_len, lens, q.dtype, q.device)
            bufs = self._pad_cache.get(key)
            if bufs is None:
                tq = torch.zeros((bg, pad_len, heads, dim_k), dtype=q.dtype, device=q.device)
                tk = torch.zeros_like(tq)
                tg = torch.zeros_like(tq)
                tv = torch.zeros((bg, pad_len, heads, dim_v), dtype=v.dtype, device=v.device)
                bufs = (tq, tk, tg, tv)
                self._pad_cache[key] = bufs
            tq, tk, tg, tv = bufs
            for r, (idx, start, ln) in enumerate(rows):
                sl = slice(start, start + ln)
                tq[r, :ln].copy_(q[0, sl])
                tk[r, :ln].copy_(k[0, sl])
                tv[r, :ln].copy_(v[0, sl])
                tg[r, :ln].copy_(g[0, sl])
            if has_state:
                first_idx = rows[0][0]
                consecutive = all(rows[r][0] == first_idx + r for r in range(bg))
                if bg == 1:
                    state_g = initial_state[first_idx:first_idx + 1]
                elif consecutive:
                    state_g = initial_state[first_idx:first_idx + bg]
                else:
                    state_g = torch.stack([initial_state[idx] for idx, _, _ in rows])
            else:
                state_g = None
            build = _compiled_pipeline(
                bg, pad_len, heads, dim_k, dim_v, q.dtype, self.scale, has_state, pc,
            )
            o_g, fs_g = run_pipeline(build, tq, tk, tv, tg, state_g)
            for r, (idx, start, ln) in enumerate(rows):
                o[0, start:start + ln].copy_(o_g[r, :ln])
                final_state[idx].copy_(fs_g[r])
        return o, final_state

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        initial_state: Optional[torch.Tensor] = None,
        cu_seqlens: Optional[torch.Tensor] = None,
        cu_seqlens_cpu: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self._require_devices(q=q, k=k, v=v, g=g, initial_state=initial_state)
        if cu_seqlens is not None or cu_seqlens_cpu is not None:
            return self._forward_varlen(q, k, v, g, initial_state, cu_seqlens, cu_seqlens_cpu)
        if self._is_decode:
            if self.call.has_initial_state:
                if initial_state is None:
                    raise ValueError("the call supplies initial_state, but none was passed")
                state = initial_state
            else:
                state = torch.empty(1, dtype=torch.float32, device=q.device)
            return self._decode(q, k, v, g, state)
        o, final_state = run_pipeline(self._build, q, k, v, g, initial_state)
        return o, final_state


register_kernel_type("GLAFwdOp", "ascend", AscendGLAFwdKernel)
