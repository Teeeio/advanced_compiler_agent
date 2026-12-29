"""Ascend 950 selective scan v5: decode (seqlen == 1) on the vector unit.

The shipped ``ascend`` (v1) kernel walks one channel per thread in SimtVF and keeps the 16
states in a local array.  For the manifest decode cases that is the right arithmetic but
the wrong engine and the wrong memory access pattern:

  * 5.24 M scalar ``expf`` calls (one per (channel, state)) -- the vector unit's ``vexp``
    does 64 of them per instruction; a side-by-side probe showed the two agree bitwise
    for the manifest inputs;
  * thread ``j`` owns channel ``d = j`` and reads ``Init[b, d, 0:16]`` (16 consecutive
    floats, 64 B), so the 32 lanes of a warp touch addresses 64 B apart: an 8-way sector
    amplification on the two dominant tensors (``initial_states`` read +
    ``final_states`` write = 42 of the 45 MB the decode-b64 case requires).  Measured:
    0.312 ms = 144 GB/s.

v5 keeps v1's arithmetic exactly and changes the engine/layout:

  * state update on the SimdVF vector unit, 64 lanes = 4 channels x 16 states, with the
    same fused multiply-add as v1: ``state = (dt*u)*B + exp(dt*A)*state``; ``dt`` and
    ``dt*u`` are computed once per channel in a SimtVF pass with v1's scalar expressions;
  * ``Init``/``Final`` and ``A`` are moved by ``T.copy`` in 4 KiB contiguous runs
    (coalesced), and the state tile is held in UB between the copy in and the copy out;
  * one state row per (channel, state); the readout is a SimtVF pass with one thread per
    channel that accumulates ``acc = acc + state*C`` in state order and then applies the
    skip and the gate with v1's exact scalar expressions, so the bit pattern of both
    outputs matches v1 (verified: 0/5,242,880 final and 0/327,680 y differences on
    decode-b64; all step-decode test shapes 0 diff).
"""

import functools
import os

import tilelang
import tilelang.ascend.language as T
import torch

from tileops.backend import register_kernel_type
from tileops.kernels.kernel_base import Kernel
from tileops.kernels.mamba.call_spec import SelectiveScanFwdInterface

__all__ = ["AscendSelectiveScanV5Kernel"]

_THREADS = 256
_STATES = 16
_CH = 4
_LANES = _CH * _STATES


def _forced() -> bool:
    """``TILEOPS_SS_DECODE_V5=1`` enables v5; unset keeps the shipped v1 decode path."""
    return os.environ.get("TILEOPS_SS_DECODE_V5", "0") in ("1", "true", "True")


def _tile_for(batch: int, dim: int, groups: int) -> int | None:
    """Largest channel tile (a multiple of 4) that fits a block and stays in one group."""
    candidates = (512, 256, 128, 64)
    if batch < 8:
        candidates = (64,)
    per_group = dim // groups
    for t in candidates:
        if dim % t == 0 and per_group % t == 0 and t % _CH == 0:
            return t
    return None


@functools.lru_cache(maxsize=64)
def _scan(batch, dim, states, groups, dtype, skip, gate, bias, initial, softplus, tile):
    assert states == _STATES
    assert dim % tile == 0 and tile % _CH == 0
    ntiles = dim // tile
    per_group = dim // groups
    chunks = tile // _CH
    channel_reps = max(1, tile // _THREADS)
    # State-major readout tile with an 8-float row pad (32 B aligned) so the SimtVF
    # readout reads it coalesced and the vector scatter writes spread across UB banks.
    tstride = tile + 8
    wide = dtype == "float32"

    @T.prim_func
    def main(
        U: T.Tensor((batch, dim, 1), dtype),
        Delta: T.Tensor((batch, dim, 1), dtype),
        A: T.Tensor((dim, states), "float32"),
        B_in: T.Tensor((batch, groups, states, 1), dtype),
        C_in: T.Tensor((batch, groups, states, 1), dtype),
        D: T.Tensor((dim,), "float32"),
        Z: T.Tensor((batch, dim, 1), dtype),
        Bias: T.Tensor((dim,), "float32"),
        Seq: T.Tensor((batch, 1), "int32"),
        Init: T.Tensor((batch, dim, states), "float32"),
        Y: T.Tensor((batch, dim, 1), dtype),
        Final: T.Tensor((batch, dim, states), "float32"),
    ):
        with T.Kernel(batch * ntiles) as bx:
            b = bx // ntiles
            d0 = (bx % ntiles) * tile
            g = d0 // per_group
            state_ub = T.alloc_shared((tile, states), "float32")
            state_t = T.alloc_shared((states, tstride), "float32")
            a_ub = T.alloc_shared((tile, states), "float32")
            dtp = T.alloc_shared((tile,), "float32")
            dtu = T.alloc_shared((tile,), "float32")
            u_ub = T.alloc_shared((tile,), "float32")
            # 64-wide so a full-vector vld is in bounds; lanes 16..63 are never selected.
            bf = T.alloc_shared((_LANES,), "float32")
            cf = T.alloc_shared((_LANES,), "float32")
            idx_u = T.alloc_shared((_LANES,), "uint32")
            idx_pat = T.alloc_shared((_LANES,), "uint32")
            idx_perm = T.alloc_shared((_LANES,), "uint32")
            idx_sc = T.alloc_shared((_LANES,), "uint32")

            # Per-channel dt, dt*u and u once, plus the group's B/C rows and the two lane
            # index vectors.  dt/dtu use v1's scalar expressions, so they are bit-identical.
            with T.SimtVF(threads=_THREADS):
                for rep in T.serial(channel_reps):
                    for c0 in T.Parallel(_THREADS, coalesced_width=T.int32(1)):
                        c = rep * _THREADS + c0
                        if c < tile:
                            d = d0 + c
                            dt = T.cast(Delta[b, d, 0], "float32")
                            if bias:
                                dt = dt + Bias[d]
                            if softplus:
                                dt = T.if_then_else(
                                    dt > 20, dt, T.log(1 + T.exp(T.min(dt, 20)))
                                )
                            uv = T.cast(U[b, d, 0], "float32")
                            dtp[c] = dt
                            u_ub[c] = uv
                            dtu[c] = dt * uv
                for n in T.Parallel(states):
                    bf[n] = T.cast(B_in[b, g, n, 0], "float32")
                    cf[n] = T.cast(C_in[b, g, n, 0], "float32")
                for i in T.Parallel(_LANES):
                    idx_u[i] = T.cast(i // states, "uint32")
                    idx_pat[i] = T.cast(i % states, "uint32")
                    # (channel, state) -> (state, channel) within the 64-lane register,
                    # and the state-major destination offsets of that permutation.
                    idx_perm[i] = T.cast((i % _CH) * states + (i // _CH), "uint32")
                    idx_sc[i] = T.cast((i // _CH) * tstride + (i % _CH), "uint32")

            if initial:
                T.copy(Init[b, d0 : d0 + tile, 0:states], state_ub)
            T.copy(A[d0 : d0 + tile, 0:states], a_ub)

            with T.SimdVF():
                full = T.simd.pset(32)
                iu = T.simd.alloc_local(1, "uint32")
                ipat = T.simd.alloc_local(1, "uint32")
                t1 = T.simd.alloc_local(1, "float32")
                t2 = T.simd.alloc_local(1, "float32")
                st = T.simd.alloc_local(1, "float32")
                av = T.simd.alloc_local(1, "float32")
                dtv = T.simd.alloc_local(1, "float32")
                duv = T.simd.alloc_local(1, "float32")
                term = T.simd.alloc_local(1, "float32")
                iperm = T.simd.alloc_local(1, "uint32")
                isc = T.simd.alloc_local(1, "uint32")
                pv = T.simd.alloc_local(1, "float32")
                iu[0] = T.simd.vld(idx_u[0])
                ipat[0] = T.simd.vld(idx_pat[0])
                iperm[0] = T.simd.vld(idx_perm[0])
                isc[0] = T.simd.vld(idx_sc[0])
                t1[0] = T.simd.vselr(T.simd.vld(bf[0]), ipat[0])
                t2[0] = T.simd.vselr(T.simd.vld(cf[0]), ipat[0])
                if not initial:
                    st[0] = T.simd.vdup(T.float32(0), "float32", full)
                    for chunk in T.serial(chunks):
                        T.simd.vsts(state_ub[chunk * _CH, 0], st[0], full)
                for chunk in T.serial(chunks):
                    st[0] = T.simd.vld(state_ub[chunk * _CH, 0])
                    av[0] = T.simd.vld(a_ub[chunk * _CH, 0])
                    dtv[0] = T.simd.vgather2(dtp[chunk * _CH], iu[0])
                    duv[0] = T.simd.vgather2(dtu[chunk * _CH], iu[0])
                    # (dt*u)*B + exp(dt*A)*state, contracted into one multiply-add as v1.
                    term[0] = T.simd.vmul(duv[0], t1[0], full)
                    T.simd.vmula(
                        term[0],
                        T.simd.vexp(T.simd.vmul(dtv[0], av[0], full), full),
                        st[0],
                        full,
                    )
                    T.simd.vsts(state_ub[chunk * _CH, 0], term[0], full)
                    pv[0] = T.simd.vselr(term[0], iperm[0])
                    T.simd.vscatter(
                        pv[0],
                        state_t[0, 0],
                        T.simd.vadds(isc[0], T.cast(chunk * _CH, "uint32"), full),
                        full,
                    )

            T.copy(state_ub, Final[b, d0 : d0 + tile, 0:states], l2_cache_ctrl=8)

            # Readout: one thread per channel, sequential over the states in state order,
            # then the skip and the gate with v1's exact expressions.
            with T.SimtVF(threads=_THREADS):
                for rep in T.serial(channel_reps):
                    for c0 in T.Parallel(_THREADS, coalesced_width=T.int32(1)):
                        c = rep * _THREADS + c0
                        if c < tile:
                            d = d0 + c
                            acc = T.alloc_local((1,), "float32")
                            acc[0] = 0
                            for n in T.unroll(states):
                                acc[0] = acc[0] + state_t[n, c] * cf[n]
                            if skip:
                                acc[0] = acc[0] + D[d] * u_ub[c]
                            if gate:
                                z = T.cast(Z[b, d, 0], "float32")
                                acc[0] = acc[0] * z / (1 + T.exp(z * T.float32(-1.0)))
                            Y[b, d, 0] = T.cast(acc[0], dtype)

    return tilelang.compile(main, target="ascend", out_idx=[10, 11])


class AscendSelectiveScanV5Kernel(Kernel, SelectiveScanFwdInterface):
    """Decode scan: vectorized state update, coalesced state traffic, exact readout."""

    devices = frozenset({"npu"})
    preferred_over = frozenset(
        {"ascend", "ascend-v2", "ascend-v4", "ascend-v4b", "ascend-v4g", "ascend-v4j"}
    )

    @classmethod
    def refusal(cls, call):
        if not _forced():
            return "TILEOPS_SS_DECODE_V5 is off; the shipped decode path serves"
        if call.seqlen != 1:
            return f"v5 serves the decode step only, got seqlen={call.seqlen}"
        if call.dstate != _STATES:
            return f"v5 maps {_STATES} states to 16 lanes, got dstate={call.dstate}"
        if call.dim % _STATES:
            return f"v5 needs dim divisible by {_STATES}, got dim={call.dim}"
        if call.dim // call.groups % _STATES:
            return (
                f"v5 keeps a block inside one state group, got "
                f"{call.dim // call.groups} channels per group"
            )
        if _tile_for(1, call.dim, call.groups) is None:
            return f"v5 has no channel tile for dim={call.dim}, groups={call.groups}"
        return super().refusal(call)

    def __init__(self, call):
        reason = self.refusal(call)
        if reason is not None:
            raise ValueError(reason)
        super().__init__(device_index=call.device.index)
        self._call = call
        self._runs: dict[int, object] = {}
        self._dim, self._states = call.dim, call.dstate
        self._float = torch.empty(call.dim, dtype=torch.float32, device=call.device)
        self._dtype = self.dtype_to_str(call.dtype)
        self._skip, self._gate = call.has_skip, call.has_gate
        self._bias, self._init, self._softplus = call.has_bias, call.has_init, call.softplus

    def _run_for(self, batch: int):
        run = self._runs.get(batch)
        if run is None:
            tile = _tile_for(batch, self._dim, self._call.groups)
            run = _scan(
                batch,
                self._dim,
                self._states,
                self._call.groups,
                self._dtype,
                self._skip,
                self._gate,
                self._bias,
                self._init,
                self._softplus,
                tile,
            )
            self._runs[batch] = run
        return run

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
            seq_idx = torch.empty((u.shape[0], 1), dtype=torch.int32, device=u.device)
        if initial_states is None:
            # The kernel never reads Init when the call has no initial state.
            initial_states = torch.empty(
                (u.shape[0], self._dim, self._states),
                dtype=torch.float32,
                device=u.device,
            )
        return self._run_for(u.shape[0])(
            u,
            delta,
            A,
            B_in,
            C_in,
            self._float if D_in is None else D_in,
            u if z is None else z,
            self._float if delta_bias is None else delta_bias,
            seq_idx,
            initial_states,
        )


register_kernel_type("SelectiveScanFwdOp", "ascend-v5", AscendSelectiveScanV5Kernel)
