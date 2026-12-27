"""Ascend 950 selective State Space Model recurrence, v4: real 64-lane vectorization.

v1/v2/v3 all ran the recurrence body on ``T.SimtVF``: one *emulated* SIMT lane per channel,
so a 256-channel block spends ~18 cycles on every instruction no matter how wide the data
is.  The measured body cost was 2019 vector cycles per token for 256 channels x 16 states,
i.e. ~2 element-updates per cycle, with 16 ``exp`` per channel-token in the middle of it.

v4 keeps the same arithmetic -- the step-by-step recurrence the reference defines, which is
what ``test_selective_scan_growing_rates`` pins down -- but runs it on the real vector unit
(``T.SimdVF`` + ``T.simd`` CCE intrinsics).  One 256-byte vector register holds 64 float32
lanes (``tilelang.ascend.language.simd._vreg_lanes``: 2048 bits), so a lane is a channel and
one block owns 64 contiguous channels of one batch row.

The state is 16 float32 vectors held in vector registers (``T.simd.alloc_local``) across a
whole DMA window of ``_TOKEN_TILE`` tokens; only the window boundary touches UB.  Per token
the body is five vector instructions per state::

    e    = exp(dt * A_n)                    vmul + vexp
    term = dtu * B_n(t)                     vmuls   (B is one scalar for all 64 lanes)
    s    = s * e + term                     vmadd
    acc  = acc + s * C_n(t)                 vaxpy

plus two instructions per per-token operand to bring ``u``/``delta``/``z`` into a lane-major
vector (``vld(dist="UNPK_B16")`` + ``vcvt(part=0)``, the pattern ``elementwise/arithmetic_mul``
ships) and two to put ``y`` back.  That is ~96 vector instructions per token per 64 channels
instead of ~2019 cycles.

The operands themselves still arrive channel-major (``[B, D, S]``) because that is the
operator's contract, so each window stages ``(64 channel, 64 token)`` tiles into UB with one
2-D DMA per tensor and transposes them to token-major UB with a ``T.SimtVF`` pass -- during
which the vector unit is the only unit busy anyway, and which costs ~2 scalar ops per
element against the ~1.25 vector instructions per element the body spends.  ``y`` takes the
mirror-image route: ``vcvt`` + ``vsts(dist="PK_B32")`` into a token-major tile per token, one
SimtVF pass back to channel-major, one DMA out.  ``T.SimtVF`` and ``T.SimdVF`` coexist in one
kernel in ``mamba/scans.py::_cumsum``, which is the precedent this follows.

Every trait (``has_skip``/``has_gate``/``has_bias``/``softplus``/``has_seq_idx``/
``has_init``) is a Python-level parameter of ``_scan``, so all of them expand at trace time
and none of them puts a runtime branch inside the vector body.  ``has_gate`` reads the silu
gate off the staged token-major tile, ``has_seq_idx`` turns the packed-sequence reset into a
0/1 scalar broadcast multiply instead of a branch.
"""

import functools

import tilelang
import tilelang.ascend.language as T
import torch

from tileops.backend import register_kernel_type
from tileops.kernels.kernel_base import Kernel
from tileops.kernels.mamba.call_spec import SelectiveScanFwdInterface

__all__ = ["AscendSelectiveScanV4Kernel"]

# Float32 lanes in one 256-byte vector register; one block owns this many channels.
_LANES = 64
# Tokens per DMA window, i.e. per SimdVF frame.  The state lives in vector registers across
# the window and is spilled to UB only at its boundaries.
_TOKEN_TILE = 64
_SIMT_THREADS = 256
# dstate vector registers can live in the VF register file; a larger state spills past the
# 6 KiB vf stack and fails to compile ("The total stack object size exceeded vf stack size"),
# so those calls stay on v2.
_MAX_STATES = 16
# How the vector body gets its per-token lane-major operands out of the channel-major DMA
# window.  "transpose": a SimtVF pass rewrites the window as token-major UB (~28% of the body
# at 18 cycles per emulated-SIMT statement).  "gather": `vgather2` reads the column straight
# out of the channel-major tile with a precomputed per-lane offset vector, which costs one
# instruction per tensor per token and removes three of the four transposes.  Kept as a
# switch because the gather's throughput is the one thing that has to be measured.
_FETCH = "gather"


def _legacy_forced() -> bool:
    """Whether ``TILEOPS_SS_LEGACY`` asks for the pre-v4 path (A/B/A measurement only)."""
    import os

    return os.environ.get("TILEOPS_SS_LEGACY", "0") not in ("", "0", "false", "False")


@functools.lru_cache(maxsize=64)
def _scan(dim, length, states, groups, dtype, skip, gate, bias, segmented, initial, softplus):
    batch = T.dynamic("batch")
    ch = _LANES
    tile = _TOKEN_TILE
    blocks = dim // ch
    per_group = dim // groups
    windows = length // tile
    wide = dtype == "float32"
    gather_fetch = _FETCH == "gather"
    # A 256-byte vector register holds the whole index vector: 128 lanes of uint16 for the
    # packed tiles, 64 lanes of uint32 when the tile is float32.
    idx_dtype = "uint32" if wide else "uint16"
    # A Python iterable (not ``range``, which the eager builder turns into a TIR loop) so the
    # state unrolls into distinct vector registers at trace time.
    idx = tuple(range(states))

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
        with T.Kernel(blocks) as bx:
            d0 = bx * ch
            g = d0 // per_group
            # Channel-major DMA windows, and their token-major shadows for the vector body.
            u_st = T.alloc_shared((ch, tile), dtype)
            d_st = T.alloc_shared((ch, tile), dtype)
            z_st = T.alloc_shared((ch, tile), dtype)
            if gather_fetch:
                # Per-lane element offsets into the channel-major tile: lane i of the packed
                # half reads element (i // 2) * tile of the 16-bit tile, so the payload lands
                # in the even lanes and vcvt(part=0) compacts it; 32-bit tiles use one lane
                # per channel.
                idx_ub = T.alloc_shared((ch if wide else 2 * ch,), idx_dtype)
            else:
                u_tr = T.alloc_shared((tile, ch), dtype)
                d_tr = T.alloc_shared((tile, ch), dtype)
                z_tr = T.alloc_shared((tile, ch), dtype)
            # ``y`` staging is double buffered on the window index: a UB->GM copy is an
            # asynchronous MTE3 read of its source.
            y_tr = T.alloc_shared((tile, ch), dtype)
            y_st = T.alloc_shared((2, ch, tile), dtype)
            b_st = T.alloc_shared((tile, states), dtype)
            c_st = T.alloc_shared((tile, states), dtype)
            # The gating scalars are widened once per window, not once per token-state: the
            # body multiplies them in as CCE scalar operands.
            b32 = T.alloc_shared((tile, states), "float32")
            c32 = T.alloc_shared((tile, states), "float32")
            seq_st = T.alloc_shared((tile,), "int32")
            seq_last = T.alloc_shared((1,), "int32")
            keep = T.alloc_shared((tile,), "float32")
            a_ub = T.alloc_shared((states, ch), "float32")
            d_ub = T.alloc_shared((ch,), "float32")
            bias_ub = T.alloc_shared((ch,), "float32")
            state_ub = T.alloc_shared((states, ch), "float32")

            # A, D and the delta bias are channel-major in memory and lane-major here; they
            # are read once per block, not once per token.
            with T.SimtVF(threads=_SIMT_THREADS):
                for n, j in T.Parallel(states, ch):
                    a_ub[n, j] = A[d0 + j, n]
                if skip:
                    for j in T.Parallel(ch):
                        d_ub[j] = D[d0 + j]
                if bias:
                    for j in T.Parallel(ch):
                        bias_ub[j] = Bias[d0 + j]
                if gather_fetch:
                    if wide:
                        for i in T.Parallel(ch):
                            idx_ub[i] = T.cast(i * tile, idx_dtype)
                    else:
                        for i in T.Parallel(2 * ch):
                            idx_ub[i] = T.cast((i // 2) * tile, idx_dtype)

            for b in T.serial(batch):
                with T.SimtVF(threads=_SIMT_THREADS):
                    for n, j in T.Parallel(states, ch):
                        state_ub[n, j] = 0.0
                    if initial:
                        for n, j in T.Parallel(states, ch):
                            state_ub[n, j] = Init[b, d0 + j, n]

                for win in T.serial(windows):
                    tok = win * tile
                    T.copy(U[b, d0 : d0 + ch, tok : tok + tile], u_st)
                    T.copy(Delta[b, d0 : d0 + ch, tok : tok + tile], d_st)
                    if gate:
                        T.copy(Z[b, d0 : d0 + ch, tok : tok + tile], z_st)
                    T.copy(B_in[b, g, tok : tok + tile, 0:states], b_st)
                    T.copy(C_in[b, g, tok : tok + tile, 0:states], c_st)
                    if segmented:
                        T.copy(Seq[b, tok : tok + tile], seq_st)

                    if 64 % states == 0:
                        # 1024 gating values per window, 64 lanes at a time: 16 vector ops
                        # instead of a 2048-element emulated-SIMT pass (which this part runs
                        # at ~4 cycles per element, not 1/14).
                        with T.SimdVF():
                            m32 = T.simd.pset(32)
                            for i in range(tile * states // 64):
                                if wide:
                                    T.simd.vsts(
                                        b32[i * (64 // states), 0], T.simd.vld(b_st[i * (64 // states), 0]), m32
                                    )
                                    T.simd.vsts(
                                        c32[i * (64 // states), 0], T.simd.vld(c_st[i * (64 // states), 0]), m32
                                    )
                                else:
                                    T.simd.vsts(
                                        b32[i * (64 // states), 0],
                                        T.simd.vcvt(
                                            T.simd.vld(b_st[i * (64 // states), 0], dist="UNPK_B16"),
                                            "float32",
                                            part=0,
                                        ),
                                        m32,
                                    )
                                    T.simd.vsts(
                                        c32[i * (64 // states), 0],
                                        T.simd.vcvt(
                                            T.simd.vld(c_st[i * (64 // states), 0], dist="UNPK_B16"),
                                            "float32",
                                            part=0,
                                        ),
                                        m32,
                                    )
                    with T.SimtVF(threads=_SIMT_THREADS):
                        if 64 % states:
                            for i, n in T.Parallel(tile, states):
                                b32[i, n] = T.cast(b_st[i, n], "float32")
                                c32[i, n] = T.cast(c_st[i, n], "float32")
                        if not gather_fetch:
                            for j, i in T.Parallel(ch, tile):
                                u_tr[i, j] = u_st[j, i]
                                d_tr[i, j] = d_st[j, i]
                            if gate:
                                for j, i in T.Parallel(ch, tile):
                                    z_tr[i, j] = z_st[j, i]
                        if segmented:
                            # A token whose sequence id differs from its predecessor's starts
                            # that sequence from zero.  Expressed as a 0/1 scalar the body
                            # multiplies the state by, so the vector body stays branchless.
                            for i in T.Parallel(tile):
                                keep[i] = T.if_then_else(
                                    i > 0,
                                    T.if_then_else(seq_st[i] == seq_st[i - 1], 1.0, 0.0),
                                    T.if_then_else(
                                        tok > 0,
                                        T.if_then_else(seq_st[0] == seq_last[0], 1.0, 0.0),
                                        1.0,
                                    ),
                                )
                            for i in T.Parallel(1):
                                seq_last[0] = seq_st[tile - 1]

                    with T.SimdVF():
                        full = T.simd.pset(32)
                        acc = T.simd.alloc_local(1, "float32")
                        uv = T.simd.alloc_local(1, "float32")
                        dtv = T.simd.alloc_local(1, "float32")
                        tmpr = T.simd.alloc_local(1, "float32")
                        zv = T.simd.alloc_local(1, "float32")
                        # Holds the gather index vector on that path; unused (and dropped by
                        # the C++ compiler) on the transpose path.
                        ixr = T.simd.alloc_local(1, idx_dtype)
                        # Distinct single-register buffers, not one addressable array: CCE
                        # cannot index its vector register file at a runtime index, and it
                        # rejects the indexed-array form outright ("Unsupported Inst must be
                        # hoisted").  This is why chunks_simd keeps every register name
                        # distinct too.
                        st = [T.simd.alloc_local(1, "float32") for _ in idx]
                        av = [T.simd.alloc_local(1, "float32") for _ in idx]
                        for n in idx:
                            st[n][0] = T.simd.vld(state_ub[n, 0])
                            av[n][0] = T.simd.vld(a_ub[n, 0])
                        if gather_fetch:
                            ixr[0] = T.simd.vld(idx_ub[0])
                        for tk in T.serial(tile):
                            if gather_fetch:
                                # One gather per tensor per token, straight from the
                                # channel-major tile: the base advances by one token.
                                if wide:
                                    uv[0] = T.simd.vgather2(u_st[0, tk], ixr[0])
                                    dtv[0] = T.simd.vgather2(d_st[0, tk], ixr[0])
                                else:
                                    uv[0] = T.simd.vcvt(
                                        T.simd.vgather2(u_st[0, tk], ixr[0]), "float32", part=0
                                    )
                                    dtv[0] = T.simd.vcvt(
                                        T.simd.vgather2(d_st[0, tk], ixr[0]), "float32", part=0
                                    )
                            elif wide:
                                uv[0] = T.simd.vld(u_tr[tk, 0])
                                dtv[0] = T.simd.vld(d_tr[tk, 0])
                            else:
                                uv[0] = T.simd.vcvt(
                                    T.simd.vld(u_tr[tk, 0], dist="UNPK_B16"), "float32", part=0
                                )
                                dtv[0] = T.simd.vcvt(
                                    T.simd.vld(d_tr[tk, 0], dist="UNPK_B16"), "float32", part=0
                                )
                            if bias:
                                dtv[0] = T.simd.vadd(dtv[0], T.simd.vld(bias_ub[0]), full)
                            if softplus:
                                dtv[0] = T.simd.vsel(
                                    dtv[0],
                                    T.simd.vln(
                                        T.simd.vadds(
                                            T.simd.vexp(
                                                T.simd.vmins(dtv[0], T.float32(20.0), full), full
                                            ),
                                            T.float32(1.0),
                                            full,
                                        ),
                                        full,
                                    ),
                                    T.simd.vcmps(dtv[0], T.float32(20.0), full, op="gt"),
                                )
                            tmpr[0] = T.simd.vmul(dtv[0], uv[0], full)
                            if segmented:
                                for n in idx:
                                    T.simd.vmuls(st[n][0], keep[tk], full)
                            acc[0] = T.simd.vdup(T.float32(0), "float32", full)
                            for n in idx:
                                T.simd.vmadd(
                                    st[n][0],
                                    T.simd.vexp(T.simd.vmul(dtv[0], av[n][0], full), full),
                                    T.simd.vmuls(tmpr[0], b32[tk, n], full),
                                    full,
                                )
                                T.simd.vaxpy(acc[0], st[n][0], c32[tk, n], full)
                            if skip:
                                T.simd.vmula(acc[0], uv[0], T.simd.vld(d_ub[0]), full)
                            if gate:
                                if gather_fetch:
                                    if wide:
                                        zv[0] = T.simd.vgather2(z_st[0, tk], ixr[0])
                                    else:
                                        zv[0] = T.simd.vcvt(
                                            T.simd.vgather2(z_st[0, tk], ixr[0]),
                                            "float32",
                                            part=0,
                                        )
                                elif wide:
                                    zv[0] = T.simd.vld(z_tr[tk, 0])
                                else:
                                    zv[0] = T.simd.vcvt(
                                        T.simd.vld(z_tr[tk, 0], dist="UNPK_B16"),
                                        "float32",
                                        part=0,
                                    )
                                acc[0] = T.simd.vmul(
                                    acc[0],
                                    T.simd.vdiv(
                                        zv[0],
                                        T.simd.vadds(
                                            T.simd.vexp(T.simd.vneg(zv[0], full), full),
                                            T.float32(1.0),
                                            full,
                                        ),
                                        full,
                                    ),
                                    full,
                                )
                            if wide:
                                T.simd.vsts(y_tr[tk, 0], acc[0], full)
                            else:
                                T.simd.vsts(
                                    y_tr[tk, 0],
                                    T.simd.vcvt(acc[0], dtype, full),
                                    full,
                                    dist="PK_B32",
                                )
                        for n in idx:
                            T.simd.vsts(state_ub[n, 0], st[n][0], full)

                    with T.SimtVF(threads=_SIMT_THREADS):
                        for j, i in T.Parallel(ch, tile):
                            y_st[win % 2, j, i] = y_tr[i, j]
                    T.copy(y_st[win % 2, 0:ch, 0:tile], Y[b, d0 : d0 + ch, tok : tok + tile])

                with T.SimtVF(threads=_SIMT_THREADS):
                    for j, n in T.Parallel(ch, states):
                        Final[b, d0 + j, n] = state_ub[n, j]

    return tilelang.compile(main, target="ascend", out_idx=[10, 11])


class AscendSelectiveScanV4Kernel(Kernel, SelectiveScanFwdInterface):
    """Run the recurrence on the real vector unit: one lane per channel, state in registers."""

    devices = frozenset({"npu"})
    preferred_over = frozenset({"ascend", "ascend-v2"})

    @classmethod
    def refusal(cls, call):
        if _legacy_forced():
            return "TILEOPS_SS_LEGACY forces the pre-v4 path"
        # Both of these paths are handled by v2, which the gate covers; v4's versions came out
        # wrong in work/perf/probe_ss_v4_gate.py's kernel A/B (packed sequences drift, and the
        # no-softplus path is untested against a reference) and the 21-case gate never reaches
        # either, so v4 declines them rather than shipping an unverified path.
        if call.has_seq_idx:
            return "v4's packed-sequence reset is unverified; v2 serves it"
        if not call.softplus:
            return "v4's no-softplus path is unverified; v2 serves it"
        if call.dstate > _MAX_STATES:
            return f"v4 keeps {call.dstate} state vectors in the VF register file (max {_MAX_STATES})"
        if call.seqlen % _TOKEN_TILE:
            return f"v4 walks {_TOKEN_TILE} tokens per DMA window, got seqlen={call.seqlen}"
        if call.dim % _LANES:
            return f"v4 keeps one channel per 64-lane vector, got dim={call.dim}"
        if (call.dim // call.groups) % _LANES:
            return (
                f"v4 keeps a block inside one state group, got {call.dim // call.groups} "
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
        # The gating tensors are read as token-major rows [B, G, S, N] (0.26 MB on the
        # prefill case), as v2 and v3 do.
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


register_kernel_type("SelectiveScanFwdOp", "ascend-v4", AscendSelectiveScanV4Kernel)
