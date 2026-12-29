"""Ascend 950 selective scan v5p: decode (seqlen == 1) with coalesced DMA for every tensor.

v5 (``ascend-v5``) vectorises the decode state update and moves Init/A/Final with coalesced
``T.copy``, but its SimtVF passes still read Delta/U/B/C/Z/D and write Y as per-lane scalar
global accesses, and it runs one 512-channel tile per block with the whole
load -> compute -> store -> readout chain serial.  Measured 0.0576 ms on decode-b64 (49.5%
MBU) against a 25-35 us floor; the cold-cost share of the scalar global accesses is large
(the flushed small tensors cost ~14 us in a no-DMA ablation).

v5p keeps v5's exact arithmetic (bit-identical outputs vs v1) and changes the data path:

  * a persistent grid (<= 56 AIV blocks) over all batch x tile work, the tile loop is
    ``T.Pipelined(..., num_stages=2)`` with two buffer versions of every DMA-staged
    buffer, so tile N+1's Init/A/Delta/U/Z/D/B/C loads and tile N's Final/y stores overlap
    tile N's SimdVF state update and SimtVF readout;
  * every small tensor moves through UB with one coalesced ``T.copy`` (Delta, U, Z, D,
    Bias, B, C in; y out), so the SimtVF passes only touch UB and global scalar traffic
    disappears;
  * the preprocess keeps one softplus per channel (dtp is stored, dt*u is read back from
    it) and the readout keeps v5's per-channel sequential state sum, skip and gate.
"""

import functools
import os

import tilelang
import tilelang.ascend.language as T
import torch

from tileops.backend import register_kernel_type
from tileops.kernels.kernel_base import Kernel
from tileops.kernels.mamba.call_spec import SelectiveScanFwdInterface

__all__ = ["AscendSelectiveScanV5pKernel"]

_THREADS = 256
_STATES = 16
_CH = 4
_LANES = _CH * _STATES
# AIV cores on the 950; a persistent grid of at most this many blocks keeps every core busy.
_BLOCKS = 56


def _forced() -> bool:
    """``TILEOPS_SS_DECODE_V5P=1`` enables the pipelined v5; unset keeps v5/v1 serving."""
    return os.environ.get("TILEOPS_SS_DECODE_V5P", "0") in ("1", "true", "True")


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
    total = batch * ntiles
    blocks = min(_BLOCKS, total)
    steps = (total + blocks - 1) // blocks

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
        with T.Kernel(blocks) as bx:
            state_ub = T.alloc_shared((tile, states), "float32")
            state_t = T.alloc_shared((states, tstride), "float32")
            a_ub = T.alloc_shared((tile, states), "float32")
            dtp = T.alloc_shared((tile,), "float32")
            dtu = T.alloc_shared((tile,), "float32")
            u_ub = T.alloc_shared((tile,), "float32")
            # DMA-staged small tensors (coalesced T.copy instead of per-lane scalar loads).
            d_raw = T.alloc_shared((tile, 1), dtype)
            u_raw = T.alloc_shared((tile, 1), dtype)
            z_raw = T.alloc_shared((tile, 1), dtype)
            y_raw = T.alloc_shared((tile, 1), dtype)
            d_ub = T.alloc_shared((tile,), "float32")
            bias_ub = T.alloc_shared((tile,), "float32")
            b_raw = T.alloc_shared((states, 1), dtype)
            c_raw = T.alloc_shared((states, 1), dtype)
            # 64-wide so a full-vector vld is in bounds; lanes 16..63 are never selected.
            bf = T.alloc_shared((_LANES,), "float32")
            cf = T.alloc_shared((_LANES,), "float32")
            idx_u = T.alloc_shared((_LANES,), "uint32")
            idx_pat = T.alloc_shared((_LANES,), "uint32")
            idx_perm = T.alloc_shared((_LANES,), "uint32")
            idx_sc = T.alloc_shared((_LANES,), "uint32")

            # The lane-index vectors are tile-independent: build them once per block.
            with T.SimtVF(threads=_THREADS):
                for i in T.Parallel(_LANES):
                    idx_u[i] = T.cast(i // states, "uint32")
                    idx_pat[i] = T.cast(i % states, "uint32")
                    # (channel, state) -> (state, channel) within the 64-lane register,
                    # and the state-major destination offsets of that permutation.
                    idx_perm[i] = T.cast((i % _CH) * states + (i // _CH), "uint32")
                    idx_sc[i] = T.cast((i // _CH) * tstride + (i % _CH), "uint32")

            # Two versions of every buffer a DMA hands to/from a VF stage: the next tile's
            # loads and this tile's loads are in flight while the VFs run.
            T.annotate_buffer_versions(
                {
                    state_ub: 2,
                    a_ub: 2,
                    d_raw: 2,
                    u_raw: 2,
                    z_raw: 2,
                    y_raw: 2,
                    d_ub: 2,
                    bias_ub: 2,
                    b_raw: 2,
                    c_raw: 2,
                }
            )

            for step in T.Pipelined(steps, num_stages=2):
                work = step * blocks + bx
                if work < total:
                    b = work // ntiles
                    d0 = (work % ntiles) * tile
                    g = d0 // per_group

                    T.copy(Delta[b, d0 : d0 + tile, 0:1], d_raw)
                    T.copy(U[b, d0 : d0 + tile, 0:1], u_raw)
                    if gate:
                        T.copy(Z[b, d0 : d0 + tile, 0:1], z_raw)
                    if skip:
                        T.copy(D[d0 : d0 + tile], d_ub)
                    if bias:
                        T.copy(Bias[d0 : d0 + tile], bias_ub)
                    T.copy(B_in[b, g, 0:states, 0:1], b_raw)
                    T.copy(C_in[b, g, 0:states, 0:1], c_raw)
                    if initial:
                        T.copy(Init[b, d0 : d0 + tile, 0:states], state_ub)
                    else:
                        # Zero state as a standalone UB write, not inside the SimdVF: the
                        # update VF then has the same read-modify-write shape as the
                        # initial-state path (its vsts must be visible to the Final copy).
                        T.clear(state_ub)
                    T.copy(A[d0 : d0 + tile, 0:states], a_ub)

                    # Per-channel dt, dt*u and u once, plus the group's B/C rows; dt/dtu
                    # use v1's scalar expressions, so they are bit-identical.
                    with T.SimtVF(threads=_THREADS):
                        for rep in T.serial(channel_reps):
                            for c0 in T.Parallel(_THREADS, coalesced_width=T.int32(1)):
                                c = rep * _THREADS + c0
                                if c < tile:
                                    dt = T.cast(d_raw[c, 0], "float32")
                                    if bias:
                                        dt = dt + bias_ub[c]
                                    if softplus:
                                        dt = T.if_then_else(
                                            dt > 20, dt, T.log(1 + T.exp(T.min(dt, 20)))
                                        )
                                    dtp[c] = dt
                                    u_ub[c] = T.cast(u_raw[c, 0], "float32")
                        # dt*u is per-channel; reading dtp back keeps the softplus chain
                        # materialised once (the inlined form recomputes it for dtu).
                        for rep in T.serial(channel_reps):
                            for c0 in T.Parallel(_THREADS, coalesced_width=T.int32(1)):
                                c = rep * _THREADS + c0
                                if c < tile:
                                    dtu[c] = dtp[c] * u_ub[c]
                        for n in T.Parallel(states):
                            bf[n] = T.cast(b_raw[n, 0], "float32")
                            cf[n] = T.cast(c_raw[n, 0], "float32")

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

                    # Readout: one thread per channel, sequential over the states in state
                    # order, then the skip and the gate with v1's exact expressions.
                    with T.SimtVF(threads=_THREADS):
                        for rep in T.serial(channel_reps):
                            for c0 in T.Parallel(_THREADS, coalesced_width=T.int32(1)):
                                c = rep * _THREADS + c0
                                if c < tile:
                                    acc = T.alloc_local((1,), "float32")
                                    acc[0] = 0
                                    for n in T.unroll(states):
                                        acc[0] = acc[0] + state_t[n, c] * cf[n]
                                    if skip:
                                        acc[0] = acc[0] + d_ub[c] * u_ub[c]
                                    if gate:
                                        z = T.cast(z_raw[c, 0], "float32")
                                        acc[0] = acc[0] * z / (1 + T.exp(z * T.float32(-1.0)))
                                    y_raw[c, 0] = T.cast(acc[0], dtype)

                    T.copy(y_raw, Y[b, d0 : d0 + tile, 0:1])

    return tilelang.compile(main, target="ascend", out_idx=[10, 11])


class AscendSelectiveScanV5pKernel(Kernel, SelectiveScanFwdInterface):
    """Decode scan: vectorized state update, coalesced state traffic, exact readout."""

    devices = frozenset({"npu"})
    preferred_over = frozenset(
        {
            "ascend",
            "ascend-v2",
            "ascend-v4",
            "ascend-v4b",
            "ascend-v4g",
            "ascend-v4j",
            "ascend-v5",
        }
    )

    @classmethod
    def refusal(cls, call):
        if not _forced():
            return "TILEOPS_SS_DECODE_V5P is off; v5/v1 serves"
        if call.seqlen != 1:
            return f"v5p serves the decode step only, got seqlen={call.seqlen}"
        if call.dstate != _STATES:
            return f"v5p maps {_STATES} states to 16 lanes, got dstate={call.dstate}"
        if call.dim % _STATES:
            return f"v5p needs dim divisible by {_STATES}, got dim={call.dim}"
        if call.dim // call.groups % _STATES:
            return (
                f"v5p keeps a block inside one state group, got "
                f"{call.dim // call.groups} channels per group"
            )
        if _tile_for(1, call.dim, call.groups) is None:
            return f"v5p has no channel tile for dim={call.dim}, groups={call.groups}"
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


register_kernel_type("SelectiveScanFwdOp", "ascend-v5p", AscendSelectiveScanV5pKernel)
