"""Ascend 950 selective State Space Model recurrence, v2: token-major gating tensors.

The shipped kernel walks ``for t in T.serial(length)`` with one channel per lane and reads
``B[b, g, n, t]`` / ``C[b, g, n, t]`` for every one of the ``n = dstate`` states. Those two
reads stride ``length`` elements apart, so a lane issues ``2 * dstate`` sector fetches per
token that no neighbour shares. Rebuilding the same body with the gating tensors in a
token-major ``[B, G, S, N]`` layout (and with the reads removed altogether) measured the
layout change alone at 1.75x, and the loads at essentially that entire difference:

    [B, G, N, S]   135.0 ms      without the B/C reads   76.1 ms
    [B, G, S, N]    77.0 ms      both removed            65.5 ms

So ``forward`` publishes a token-major copy of ``B_in``/``C_in`` (2 * B * G * S * N
elements, 0.26 MB on the ``mamba-2.8b-prefill`` case) and the kernel reads contiguous rows.
The per-token body is additionally unrolled two tokens deep, halving the loop and address
arithmetic around a dependency chain that is 16 states wide anyway.

Everything else -- the packed-sequence resets, the softplus, the skip, the gate, the
optional bias and initial state, and the ``[B, D, S]`` layout of the scan itself -- is
unchanged, because those were not the cost.
"""

import functools

import tilelang
import tilelang.ascend.language as T
import torch

from tileops.backend import register_kernel_type
from tileops.kernels.kernel_base import Kernel
from tileops.kernels.mamba.call_spec import SelectiveScanFwdInterface

__all__ = ["AscendSelectiveScanV2Kernel"]

# One SIMT lane per channel, as in the shipped kernel; this is the emulated lane width of
# one AI vector core.
_THREADS = 256
# Grid of AI cores. Only ``ceil(B * D / _THREADS)`` of them carry channels on the manifest
# shapes (20 on the 2.8b prefill case), the rest leave the moment they see no channel.
_BLOCKS = 64
# Tokens per unrolled step of the scan.
_TOKEN_STEP = 2


@functools.lru_cache(maxsize=64)
def _scan(dim, length, states, groups, dtype, skip, gate, bias, segmented, initial, softplus):
    batch = T.dynamic("batch")
    blocks = _BLOCKS
    channels = batch * dim
    tokens = length // _TOKEN_STEP

    @T.prim_func
    def main(
        U: T.Tensor((batch, dim, length), dtype),
        Delta: T.Tensor((batch, dim, length), dtype),
        A: T.Tensor((dim, states), "float32"),
        B_in: T.Tensor((batch, groups, length, states), dtype),
        C_in: T.Tensor((batch, groups, length, states), dtype),
        D: T.Tensor((dim,), "float32"),
        Z: T.Tensor((batch, dim, length), dtype),
        Bias: T.Tensor((dim,), "float32"),
        Seq: T.Tensor((batch, length), "int32"),
        Init: T.Tensor((batch, dim, states), "float32"),
        Y: T.Tensor((batch, dim, length), dtype),
        Final: T.Tensor((batch, dim, states), "float32"),
    ):
        with T.Kernel(blocks) as bx, T.SimtVF(threads=_THREADS):
            for step in T.serial(T.ceildiv(channels, blocks * _THREADS)):
                for j in T.Parallel(_THREADS, coalesced_width=T.int32(1)):
                    channel = (step * blocks + bx) * _THREADS + j
                    if channel < channels:
                        b, d = channel // dim, channel % dim
                        g = d // (dim // groups)
                        state = T.alloc_local((states,), "float32")
                        decay = T.alloc_local((states,), "float32")
                        for n in T.unroll(states):
                            state[n] = 0
                            if initial:
                                state[n] = Init[b, d, n]
                            decay[n] = A[d, n]
                        for ti in T.serial(tokens):
                            for tk in T.unroll(_TOKEN_STEP):
                                t = ti * _TOKEN_STEP + tk
                                if segmented and t > 0 and Seq[b, t] != Seq[b, T.max(0, t - 1)]:
                                    for n in T.unroll(states):
                                        state[n] = 0
                                dt = T.cast(Delta[b, d, t], "float32")
                                if bias:
                                    dt = dt + Bias[d]
                                if softplus:
                                    dt = T.if_then_else(
                                        dt > 20, dt, T.log(1 + T.exp(T.min(dt, 20)))
                                    )
                                u = T.cast(U[b, d, t], "float32")
                                acc = T.alloc_local((1,), "float32")
                                acc[0] = 0
                                for n in T.unroll(states):
                                    state[n] = T.exp(dt * decay[n]) * state[n] + dt * u * T.cast(
                                        B_in[b, g, t, n], "float32"
                                    )
                                    acc[0] = acc[0] + state[n] * T.cast(
                                        C_in[b, g, t, n], "float32"
                                    )
                                if skip:
                                    acc[0] = acc[0] + D[d] * u
                                if gate:
                                    z = T.cast(Z[b, d, t], "float32")
                                    acc[0] = acc[0] * z / (1 + T.exp(-z))
                                Y[b, d, t] = T.cast(acc[0], dtype)
                        for n in T.unroll(states):
                            Final[b, d, n] = state[n]

    return tilelang.compile(main, target="ascend", out_idx=[10, 11])


class AscendSelectiveScanV2Kernel(Kernel, SelectiveScanFwdInterface):
    """Scan the recurrent state with token-major gating tensors and a two-token step."""

    devices = frozenset({"npu"})
    preferred_over = frozenset({"ascend"})

    @classmethod
    def refusal(cls, call):
        if call.seqlen % _TOKEN_STEP:
            return f"v2 steps {_TOKEN_STEP} tokens at a time, got seqlen={call.seqlen}"
        if call.dim % _THREADS:
            return f"v2 keeps one channel per lane, got dim={call.dim}"
        if (call.dim // call.groups) % _THREADS:
            return (
                f"v2 keeps a block inside one state group, got {call.dim // call.groups} "
                "channels per group"
            )
        return super().refusal(call)

    def __init__(self, call):
        reason = self.refusal(call)
        if reason is not None:
            raise ValueError(reason)
        super().__init__(device_index=call.device.index)
        self._run = _scan(
            call.dim,
            call.seqlen,
            call.dstate,
            call.groups,
            self.dtype_to_str(call.dtype),
            call.has_skip,
            call.has_gate,
            call.has_bias,
            call.has_seq_idx,
            call.has_init,
            call.softplus,
        )
        self._dim, self._states = call.dim, call.dstate
        self._float = torch.empty(call.dim, dtype=torch.float32, device=call.device)

    def forward(
        self,
        u,
        delta,
        A,
        B_in,
        C_in,
        D_in=None,
        z=None,
        delta_bias=None,
        seq_idx=None,
        initial_states=None,
    ):
        if seq_idx is None:
            seq_idx = torch.empty((u.shape[0], u.shape[2]), dtype=torch.int32, device=u.device)
        if initial_states is None:
            initial_states = torch.empty(
                (u.shape[0], self._dim, self._states), dtype=torch.float32, device=u.device
            )
        # Publish the token-major gating tensors this kernel reads: [B, G, S, N] instead of
        # the [B, G, N, S] the contract hands over.
        b_tok = B_in.permute(0, 1, 3, 2).contiguous()
        c_tok = C_in.permute(0, 1, 3, 2).contiguous()
        return self._run(
            u,
            delta,
            A,
            b_tok,
            c_tok,
            self._float if D_in is None else D_in,
            u if z is None else z,
            self._float if delta_bias is None else delta_bias,
            seq_idx,
            initial_states,
        )


register_kernel_type("SelectiveScanFwdOp", "ascend-v2", AscendSelectiveScanV2Kernel)
