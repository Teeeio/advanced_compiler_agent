"""Ascend 950 selective scan v4b: state in the lane dimension (64 lanes = 16 states x 4 ch).

The v4 body vectorizes over channels, which forces the state to be 16 separate 64-lane
registers *and* every per-(token,state) gating value to arrive as a scalar operand -- 12.7
cycles each on this part, 32 per token, 38% of the body; and the 16 state + 16 A registers
saturate the 6144 B (24 slot) vf stack so no cheaper form fits (see the note's slot table).

v4b turns the layout around: a lane is a (state, channel) pair, c*16 + n, so
  * the whole state of a block is ONE 64-lane register (and A is one more),
  * ``dt``/``u``/``z`` (per channel) and ``B``/``C`` (per state) both become ordinary vector
    operands -- no scalar operand, no broadcast, no 24-slot wall,
  * the readout ``y[c] = sum_n s[c,n] C[c,n]`` becomes a 4-step pairwise-add tree over the
    contiguous 16-lane groups (``vcpadd``), leaving the four channel sums in lanes 0..3,
  * a block therefore owns 4 channels, so there are dim/4 = 1280 blocks on the manifest case.

The per-channel operands are replicated across the 16 state lanes with a ``vgather2`` whose
index vector is built once per block (one instruction per tensor per token), which is how the
16x replication costs UB traffic instead of 16x HBM traffic.
"""

"""Ascend 950 selective scan v4js: v4j with the two per-window SimtVF elementwise passes
(softplus / dt*u / silu gate, and the skip+gate+cast epilogue) rewritten as SimdVF.

v4j's two SimtVF passes are 34% of the prefill kernel (ablation, 2026-12-21).  The SimdVF
formulas are bit-identical to the scalar ones on the manifest data (probe_ss_prep_bits.py):
softplus = vsel(v, vln(vadds(vexp(vmins(v, 20)), 1)), vcmps(v, 20, gt)); the silu gate uses
`vdiv(..., precision="ftz_true")` (the bare hardware divide the scalar `/` lowers to — the
default precise vdiv is 1 ulp off on 9.3% of lanes); the epilogue reads the per-token channel
sums out of y4 with one vgather2 (index = i*64) and narrows with vcvt + PK_B32.

Only the non-packed path is handled here (packed keeps v4j).  Gate: TILEOPS_SS_V4J_SIMD=1.
"""

import functools
import os

import tilelang
import tilelang.ascend.language as T
import torch

from tileops.backend import register_kernel_type
from tileops.kernels.kernel_base import Kernel
from tileops.kernels.mamba.call_spec import SelectiveScanFwdInterface

__all__ = ["AscendSelectiveScanV4jsKernel"]

# Channels per block: 64 lanes = states x channels, and dstate <= 16 keeps the 16-lane groups
# inside one vector register so vcpadd's four halvings land the four sums in lanes 0..3.
_CH = 4
_TOKEN_TILE = 128
_SIMT_THREADS = 256


def _legacy_forced() -> bool:
    return os.environ.get("TILEOPS_SS_LEGACY", "0") not in ("", "0", "false", "False")


def _v4g_disabled() -> bool:
    """``TILEOPS_SS_NO_V4G=1`` keeps v4b serving, for the A/B measurement."""
    return os.environ.get("TILEOPS_SS_NO_V4G", "0") not in ("", "0", "false", "False")


def _v4b_disabled() -> bool:
    """``TILEOPS_SS_NO_V4B=1`` keeps the earlier v4 path serving, for the A/B measurement."""
    return os.environ.get("TILEOPS_SS_NO_V4B", "0") not in ("", "0", "false", "False")


def _v4j_packed() -> bool:
    """``TILEOPS_SS_V4J_PACKED=1`` lets v4j serve packed calls (per-token seq_idx reset)."""
    return os.environ.get("TILEOPS_SS_V4J_PACKED", "0") not in ("", "0", "false", "False")


def _v4j_simd() -> bool:
    """``TILEOPS_SS_V4J_SIMD=1`` enables the SimdVF prep/epilogue v4js kernel."""
    return os.environ.get("TILEOPS_SS_V4J_SIMD", "0") not in ("", "0", "false", "False")


def _v4j_bc4() -> bool:
    """``TILEOPS_SS_V4J_BC4=1`` reuses one B/C 64-lane vld across states-per-vector tokens."""
    return os.environ.get("TILEOPS_SS_V4J_BC4", "0") not in ("", "0", "false", "False")


def _v4j_packed_simd() -> bool:
    """``TILEOPS_SS_V4J_PACKED_SIMD=1`` lets v4js serve packed (seq_idx) calls."""
    return os.environ.get("TILEOPS_SS_V4J_PACKED_SIMD", "0") not in ("", "0", "false", "False")


def _v4j_fma() -> bool:
    """``TILEOPS_SS_V4J_FMA=1`` uses one fused vmula for the state update (1-op chain)."""
    return os.environ.get("TILEOPS_SS_V4J_FMA", "0") not in ("", "0", "false", "False")


def _v4j_pipe() -> int:
    """``TILEOPS_SS_V4J_PIPE``: 0 (default) off; 1 = 2-token ping-pong software pipeline
    (pre-issues the next token's gathers/vld/vselr); 2 = mode 1 + one shared 64-lane B/C
    vld across the 4 tokens it covers (dstate=16; other dstate stays on mode 1)."""
    v = os.environ.get("TILEOPS_SS_V4J_PIPE", "0")
    if v in ("", "0", "false", "False"):
        return 0
    return 2 if v in ("2", "bc", "bc4") else 1


def _v4j_wide() -> bool:
    """``TILEOPS_SS_V4J_WIDE=1`` lets v4j serve dstate > 16 (64 lanes = 2 ch x 32 states)."""
    return os.environ.get("TILEOPS_SS_V4J_WIDE", "0") not in ("", "0", "false", "False")


@functools.lru_cache(maxsize=64)
def _scan(dim, length, states, groups, dtype, skip, gate, bias, segmented, initial, softplus, bc4, fma, pipe):
    batch = T.dynamic("batch")
    # dstate <= 16 keeps the shipped 4 channels per block; the wide branch packs
    # 64 lanes as (64 // states) channels x states (dstate 32 -> 2 channels).
    ch = 64 // states if states > 16 else _CH
    tile = _TOKEN_TILE
    lanes = ch * states
    blocks = dim // ch
    per_group = dim // groups
    windows = length // tile
    wide = dtype == "float32"
    idx_dtype = "uint32" if wide else "uint16"
    idx = tuple(range(states))
    # 16-lane groups need log2(states) halvings to reach one sum per group, and the y staging
    # store always writes a full 64-lane vector.
    nsteps = states.bit_length() - 1
    # states=16 -> vcgadd(8-lane groups) + vcpadd(adjacent pairs) == the four 16-lane sums
    cg_first = states >= 16
    assert 1 << nsteps == states, "v4b needs a power-of-two dstate"
    ystride = 64
    # tokens covered by one 64-lane B/C vld (states are 16 or 32 floats wide)
    group = 64 // states if states >= 16 else 1
    bc4_ok = bc4 and group > 1
    fma_ok = fma and not bc4_ok
    # Software pipeline: mode 1 = 2-token ping-pong of the dt/dt*u gathers; mode 2 also
    # shares one 64-lane B/C vld across the group=4 tokens it covers (dstate=16 only; other
    # dstate falls back to mode 1). Prefetch may step past the window's last token, so
    # dtp/dup row width is padded and idx_u32 uses that width for its channel offsets.
    # Measured 2026-12-21: on the packed/segmented cases the 4-token shared-vld form is
    # 0.6% slower than mode 1 (extra live rst/zero regs + the vsel reset on the st chain),
    # so mode 2 uses the shared-vld form only when not segmented.
    pipe_mode = pipe if fma_ok else 0
    pipe_plain = pipe_mode == 1 or (pipe_mode == 2 and (group != 4 or segmented))
    pipe_bc4 = pipe_mode == 2 and group == 4 and not segmented
    pipe_ok = pipe_mode > 0
    # +8 keeps each row 32 B aligned (vsts in the prep pass needs that); prefetch steps at
    # most 4 tokens past the window, so the pad stays fully in-bounds.
    dtw = tile + 8 if pipe_ok else tile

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
            u_st = T.alloc_shared((ch, tile), dtype)
            d_st = T.alloc_shared((ch, tile), dtype)
            z_st = T.alloc_shared((ch, tile), dtype)
            b_st = T.alloc_shared((tile, states), dtype)
            c_st = T.alloc_shared((tile, states), dtype)
            b32 = T.alloc_shared((tile + 4, states), "float32")
            c32 = T.alloc_shared((tile + 4, states), "float32")
            # Replicated over the state lanes: lane c*states+n holds B/C[t, n] for all four
            # channels.  Built with one vector op per token, read by the body as one vld.
            # One 64-lane vector per per-channel constant, replicated over the state lanes.
            a_rep = T.alloc_shared((ystride,), "float32")
            bias_rep = T.alloc_shared((ystride,), "float32")
            d_rep = T.alloc_shared((ystride,), "float32")
            state_ub = T.alloc_shared((ystride,), "float32")
            # Per-token channel sums land in lanes 0..3 of a 64-lane store; this buffer keeps
            # them at tk*64 so the SimtVF pass can pick the four live lanes.
            y4 = T.alloc_shared((tile * ystride,), "float32")
            dtp = T.alloc_shared((ch, dtw), "float32")
            gp = T.alloc_shared((ch, tile), "float32")
            dup = T.alloc_shared((ch, dtw), "float32")
            # Per-token packed-sequence restart flag (only written/read when segmented).
            rst = T.alloc_shared((tile,), "float32")
            bias_c = T.alloc_shared((ch,), "float32")
            d_c = T.alloc_shared((ch,), "float32")
            y_tr = T.alloc_shared((ch, tile), dtype)
            y_dm = T.alloc_shared((2, ch, tile), dtype)
            idx_u = T.alloc_shared((ystride,) if wide else (2 * ystride,), idx_dtype)
            idx_bc = T.alloc_shared((ystride,), "uint32")
            idx_pat = T.alloc_shared((ystride,), "uint32")
            # lane c -> lane (= n=0) of channel c: the group sums end up in lanes 0.._CH-1
            idx_sel = T.alloc_shared((ystride,), "uint32")
            idx_u32 = T.alloc_shared((ystride,), "uint32")
            idx_y4 = T.alloc_shared((ystride,), "uint32")
            if bc4_ok or pipe_bc4:
                idx_patg = T.alloc_shared((group, ystride), "uint32")

            with T.SimtVF(threads=_SIMT_THREADS):
                for i in T.Parallel(ystride):
                    c = i // states
                    n = i % states
                    # lanes past _CH*states carry no data and must not read past the block
                    if i < lanes:
                        a_rep[i] = A[d0 + c, n]
                        if bias:
                            bias_rep[i] = Bias[d0 + c]
                    if skip:
                        # lanes 0.._CH-1 carry the per-channel skip, matching where the
                        # group sums land
                        d_rep[i] = D[d0 + (i % ch)]
                    if i < ch:
                        # v4g reads bias_c here but never writes it; the per-channel copies
                        # are what the hoisted dtp/dup/y stages consume.
                        if bias:
                            bias_c[i] = Bias[d0 + i]
                        if skip:
                            d_c[i] = D[d0 + i]
                    idx_bc[i] = T.cast(n, "uint32")
                    idx_sel[i] = T.cast((i % ch) * states, "uint32")
                    idx_u32[i] = T.cast((i // states) * dtw, "uint32")
                    idx_pat[i] = T.cast(i % states, "uint32")
                    idx_y4[i] = T.cast(i * ystride, "uint32")
                    if bc4_ok or pipe_bc4:
                        for jg in range(group):
                            idx_patg[jg, i] = T.cast(jg * states + (i % states), "uint32")
                # u/delta/z are read as channel c's token row, replicated over the state lanes.
                if wide:
                    for i in T.Parallel(ystride):
                        idx_u[i] = T.cast((i // states) * tile, "uint32")
                else:
                    for i in T.Parallel(2 * ystride):
                        idx_u[i] = T.cast((i // (2 * states)) * tile, "uint16")

            for b in T.serial(batch):
                with T.SimtVF(threads=_SIMT_THREADS):
                    for i in T.Parallel(ystride):
                        state_ub[i] = 0.0
                        if initial:
                            state_ub[i] = Init[b, d0 + i // states, i % states]

                for win in T.serial(windows):
                    tok = win * tile
                    T.copy(U[b, d0 : d0 + ch, tok : tok + tile], u_st)
                    T.copy(Delta[b, d0 : d0 + ch, tok : tok + tile], d_st)
                    if gate:
                        T.copy(Z[b, d0 : d0 + ch, tok : tok + tile], z_st)
                    T.copy(B_in[b, g, tok : tok + tile, 0:states], b_st)
                    T.copy(C_in[b, g, tok : tok + tile, 0:states], c_st)

                    with T.SimdVF():
                        m32 = T.simd.pset(32)
                        for i in range(tile * states // 64):
                            if wide:
                                T.simd.vsts(
                                    b32[i * (64 // states), 0],
                                    T.simd.vld(b_st[i * (64 // states), 0]),
                                    m32,
                                )
                                T.simd.vsts(
                                    c32[i * (64 // states), 0],
                                    T.simd.vld(c_st[i * (64 // states), 0]),
                                    m32,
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

                    with T.SimdVF():
                        m32 = T.simd.pset(32)
                        for j in range(ch * tile // 64):
                            c = j // (tile // 64)
                            i0 = (j % (tile // 64)) * 64
                            if wide:
                                dF = T.simd.vld(d_st[c, i0])
                                uF = T.simd.vld(u_st[c, i0])
                            else:
                                dF = T.simd.vcvt(
                                    T.simd.vld(d_st[c, i0], dist="UNPK_B16"), "float32", part=0
                                )
                                uF = T.simd.vcvt(
                                    T.simd.vld(u_st[c, i0], dist="UNPK_B16"), "float32", part=0
                                )
                            v = dF
                            if bias:
                                v = T.simd.vadd(v, T.simd.vld(bias_c[c], dist="BRC_B32"), m32)
                            if softplus:
                                vmin = T.simd.vmins(v, T.float32(20), m32)
                                lg = T.simd.vln(
                                    T.simd.vadds(T.simd.vexp(vmin, m32), T.float32(1), m32), m32
                                )
                                msk = T.simd.vcmps(v, T.float32(20), m32, op="gt")
                                v = T.simd.vsel(v, lg, msk)
                            T.simd.vsts(dtp[c, i0], v, m32)
                            T.simd.vsts(dup[c, i0], T.simd.vmul(v, uF, m32), m32)
                            if gate:
                                if wide:
                                    zF = T.simd.vld(z_st[c, i0])
                                else:
                                    zF = T.simd.vcvt(
                                        T.simd.vld(z_st[c, i0], dist="UNPK_B16"), "float32", part=0
                                    )
                                den = T.simd.vadds(
                                    T.simd.vexp(T.simd.vneg(zF, m32), m32), T.float32(1), m32
                                )
                                T.simd.vsts(
                                    gp[c, i0],
                                    T.simd.vdiv(zF, den, m32, precision="ftz_true"),
                                    m32,
                                )

                    if segmented:
                        with T.SimtVF(threads=_SIMT_THREADS):
                            for i in T.Parallel(tile):
                                if tok + i > 0 and Seq[b, tok + i] != Seq[b, tok + i - 1]:
                                    rst[i] = T.float32(1)
                                else:
                                    rst[i] = T.float32(0)

                    if pipe_plain:
                        with T.SimdVF():
                            full = T.simd.pset(32)
                            iu32p = T.simd.alloc_local(1, "uint32")
                            ipatp = T.simd.alloc_local(1, "uint32")
                            accp = T.simd.alloc_local(1, "float32")
                            stp = T.simd.alloc_local(1, "float32")
                            avp = T.simd.alloc_local(1, "float32")
                            dtA = T.simd.alloc_local(1, "float32")
                            duA = T.simd.alloc_local(1, "float32")
                            t1A = T.simd.alloc_local(1, "float32")
                            t2A = T.simd.alloc_local(1, "float32")
                            dtB = T.simd.alloc_local(1, "float32")
                            duB = T.simd.alloc_local(1, "float32")
                            t1B = T.simd.alloc_local(1, "float32")
                            t2B = T.simd.alloc_local(1, "float32")
                            brawp = T.simd.alloc_local(1, "float32")
                            crawp = T.simd.alloc_local(1, "float32")
                            termp = T.simd.alloc_local(1, "float32")
                            expp = T.simd.alloc_local(1, "float32")
                            if segmented:
                                rstv = T.simd.alloc_local(1, "float32")
                                zero = T.simd.vdup(T.float32(0), "float32", full)
                            ipatp[0] = T.simd.vld(idx_pat[0])
                            iu32p[0] = T.simd.vld(idx_u32[0])
                            stp[0] = T.simd.vld(state_ub[0])
                            avp[0] = T.simd.vld(a_rep[0])
                            # slot A: token 0 gathered/loaded before the loop
                            dtA[0] = T.simd.vgather2(dtp[0, 0], iu32p[0])
                            duA[0] = T.simd.vgather2(dup[0, 0], iu32p[0])
                            brawp[0] = T.simd.vld(b32[0, 0])
                            crawp[0] = T.simd.vld(c32[0, 0])
                            t1A[0] = T.simd.vselr(brawp[0], ipatp[0])
                            t2A[0] = T.simd.vselr(crawp[0], ipatp[0])
                            for tk2 in T.serial(tile // 2):
                                e = tk2 * 2
                                # prefetch odd token (e+1) into slot B while e computes
                                dtB[0] = T.simd.vgather2(dtp[0, e + 1], iu32p[0])
                                duB[0] = T.simd.vgather2(dup[0, e + 1], iu32p[0])
                                brawp[0] = T.simd.vld(b32[e + 1, 0])
                                crawp[0] = T.simd.vld(c32[e + 1, 0])
                                t1B[0] = T.simd.vselr(brawp[0], ipatp[0])
                                t2B[0] = T.simd.vselr(crawp[0], ipatp[0])
                                # even token (e) from slot A; same op order as the FMA loop
                                if segmented:
                                    rstv[0] = T.simd.vdup(rst[e], "float32")
                                    stp[0] = T.simd.vsel(
                                        zero,
                                        stp[0],
                                        T.simd.vcmps(rstv[0], T.float32(0.5), full, op="gt"),
                                    )
                                termp[0] = T.simd.vmul(duA[0], t1A[0], full)
                                expp[0] = T.simd.vexp(T.simd.vmul(dtA[0], avp[0], full), full)
                                T.simd.vmula(termp[0], expp[0], stp[0], full)
                                stp[0] = termp[0]
                                accp[0] = T.simd.vmul(stp[0], t2A[0], full)
                                if cg_first:
                                    accp[0] = T.simd.vcgadd(accp[0], full)
                                    for _ in range(nsteps - 3):
                                        accp[0] = T.simd.vcpadd(accp[0], full)
                                else:
                                    for _ in range(nsteps):
                                        accp[0] = T.simd.vcpadd(accp[0], full)
                                T.simd.vsts(y4[e * ystride], accp[0], full)
                                # prefetch next even token (e+2) into slot A
                                dtA[0] = T.simd.vgather2(dtp[0, e + 2], iu32p[0])
                                duA[0] = T.simd.vgather2(dup[0, e + 2], iu32p[0])
                                brawp[0] = T.simd.vld(b32[e + 2, 0])
                                crawp[0] = T.simd.vld(c32[e + 2, 0])
                                t1A[0] = T.simd.vselr(brawp[0], ipatp[0])
                                t2A[0] = T.simd.vselr(crawp[0], ipatp[0])
                                # odd token (e+1) from slot B
                                if segmented:
                                    rstv[0] = T.simd.vdup(rst[e + 1], "float32")
                                    stp[0] = T.simd.vsel(
                                        zero,
                                        stp[0],
                                        T.simd.vcmps(rstv[0], T.float32(0.5), full, op="gt"),
                                    )
                                termp[0] = T.simd.vmul(duB[0], t1B[0], full)
                                expp[0] = T.simd.vexp(T.simd.vmul(dtB[0], avp[0], full), full)
                                T.simd.vmula(termp[0], expp[0], stp[0], full)
                                stp[0] = termp[0]
                                accp[0] = T.simd.vmul(stp[0], t2B[0], full)
                                if cg_first:
                                    accp[0] = T.simd.vcgadd(accp[0], full)
                                    for _ in range(nsteps - 3):
                                        accp[0] = T.simd.vcpadd(accp[0], full)
                                else:
                                    for _ in range(nsteps):
                                        accp[0] = T.simd.vcpadd(accp[0], full)
                                T.simd.vsts(y4[(e + 1) * ystride], accp[0], full)
                            T.simd.vsts(state_ub[0], stp[0], full)

                    elif pipe_bc4:
                        with T.SimdVF():
                            full = T.simd.pset(32)
                            iu32p = T.simd.alloc_local(1, "uint32")
                            ipat0 = T.simd.alloc_local(1, "uint32")
                            ipat1 = T.simd.alloc_local(1, "uint32")
                            ipat2 = T.simd.alloc_local(1, "uint32")
                            ipat3 = T.simd.alloc_local(1, "uint32")
                            accp = T.simd.alloc_local(1, "float32")
                            stp = T.simd.alloc_local(1, "float32")
                            avp = T.simd.alloc_local(1, "float32")
                            dtA = T.simd.alloc_local(1, "float32")
                            duA = T.simd.alloc_local(1, "float32")
                            dtB = T.simd.alloc_local(1, "float32")
                            duB = T.simd.alloc_local(1, "float32")
                            brawp = T.simd.alloc_local(1, "float32")
                            crawp = T.simd.alloc_local(1, "float32")
                            termp = T.simd.alloc_local(1, "float32")
                            expp = T.simd.alloc_local(1, "float32")
                            t1p = T.simd.alloc_local(1, "float32")
                            t2p = T.simd.alloc_local(1, "float32")
                            if segmented:
                                rstv = T.simd.alloc_local(1, "float32")
                                zero = T.simd.vdup(T.float32(0), "float32", full)
                            iu32p[0] = T.simd.vld(idx_u32[0])
                            ipat0[0] = T.simd.vld(idx_pat[0])
                            ipat1[0] = T.simd.vld(idx_patg[1, 0])
                            ipat2[0] = T.simd.vld(idx_patg[2, 0])
                            ipat3[0] = T.simd.vld(idx_patg[3, 0])
                            stp[0] = T.simd.vld(state_ub[0])
                            avp[0] = T.simd.vld(a_rep[0])
                            brawp[0] = T.simd.vld(b32[0, 0])
                            crawp[0] = T.simd.vld(c32[0, 0])
                            dtA[0] = T.simd.vgather2(dtp[0, 0], iu32p[0])
                            duA[0] = T.simd.vgather2(dup[0, 0], iu32p[0])
                            for g4 in T.serial(tile // 4):
                                e = g4 * 4
                                # prefetch e+1 gathers into B; B/C vld is shared by 4 tokens
                                dtB[0] = T.simd.vgather2(dtp[0, e + 1], iu32p[0])
                                duB[0] = T.simd.vgather2(dup[0, e + 1], iu32p[0])
                                # token e from slot A
                                t1p[0] = T.simd.vselr(brawp[0], ipat0[0])
                                t2p[0] = T.simd.vselr(crawp[0], ipat0[0])
                                if segmented:
                                    rstv[0] = T.simd.vdup(rst[e], "float32")
                                    stp[0] = T.simd.vsel(
                                        zero,
                                        stp[0],
                                        T.simd.vcmps(rstv[0], T.float32(0.5), full, op="gt"),
                                    )
                                termp[0] = T.simd.vmul(duA[0], t1p[0], full)
                                expp[0] = T.simd.vexp(T.simd.vmul(dtA[0], avp[0], full), full)
                                T.simd.vmula(termp[0], expp[0], stp[0], full)
                                stp[0] = termp[0]
                                accp[0] = T.simd.vmul(stp[0], t2p[0], full)
                                if cg_first:
                                    accp[0] = T.simd.vcgadd(accp[0], full)
                                    for _ in range(nsteps - 3):
                                        accp[0] = T.simd.vcpadd(accp[0], full)
                                else:
                                    for _ in range(nsteps):
                                        accp[0] = T.simd.vcpadd(accp[0], full)
                                T.simd.vsts(y4[e * ystride], accp[0], full)
                                # prefetch e+2 gathers into A
                                dtA[0] = T.simd.vgather2(dtp[0, e + 2], iu32p[0])
                                duA[0] = T.simd.vgather2(dup[0, e + 2], iu32p[0])
                                # token e+1 from slot B
                                t1p[0] = T.simd.vselr(brawp[0], ipat1[0])
                                t2p[0] = T.simd.vselr(crawp[0], ipat1[0])
                                if segmented:
                                    rstv[0] = T.simd.vdup(rst[e + 1], "float32")
                                    stp[0] = T.simd.vsel(
                                        zero,
                                        stp[0],
                                        T.simd.vcmps(rstv[0], T.float32(0.5), full, op="gt"),
                                    )
                                termp[0] = T.simd.vmul(duB[0], t1p[0], full)
                                expp[0] = T.simd.vexp(T.simd.vmul(dtB[0], avp[0], full), full)
                                T.simd.vmula(termp[0], expp[0], stp[0], full)
                                stp[0] = termp[0]
                                accp[0] = T.simd.vmul(stp[0], t2p[0], full)
                                if cg_first:
                                    accp[0] = T.simd.vcgadd(accp[0], full)
                                    for _ in range(nsteps - 3):
                                        accp[0] = T.simd.vcpadd(accp[0], full)
                                else:
                                    for _ in range(nsteps):
                                        accp[0] = T.simd.vcpadd(accp[0], full)
                                T.simd.vsts(y4[(e + 1) * ystride], accp[0], full)
                                # prefetch e+3 gathers into B
                                dtB[0] = T.simd.vgather2(dtp[0, e + 3], iu32p[0])
                                duB[0] = T.simd.vgather2(dup[0, e + 3], iu32p[0])
                                # token e+2 from slot A
                                t1p[0] = T.simd.vselr(brawp[0], ipat2[0])
                                t2p[0] = T.simd.vselr(crawp[0], ipat2[0])
                                if segmented:
                                    rstv[0] = T.simd.vdup(rst[e + 2], "float32")
                                    stp[0] = T.simd.vsel(
                                        zero,
                                        stp[0],
                                        T.simd.vcmps(rstv[0], T.float32(0.5), full, op="gt"),
                                    )
                                termp[0] = T.simd.vmul(duA[0], t1p[0], full)
                                expp[0] = T.simd.vexp(T.simd.vmul(dtA[0], avp[0], full), full)
                                T.simd.vmula(termp[0], expp[0], stp[0], full)
                                stp[0] = termp[0]
                                accp[0] = T.simd.vmul(stp[0], t2p[0], full)
                                if cg_first:
                                    accp[0] = T.simd.vcgadd(accp[0], full)
                                    for _ in range(nsteps - 3):
                                        accp[0] = T.simd.vcpadd(accp[0], full)
                                else:
                                    for _ in range(nsteps):
                                        accp[0] = T.simd.vcpadd(accp[0], full)
                                T.simd.vsts(y4[(e + 2) * ystride], accp[0], full)
                                # prefetch e+4 gathers into A
                                dtA[0] = T.simd.vgather2(dtp[0, e + 4], iu32p[0])
                                duA[0] = T.simd.vgather2(dup[0, e + 4], iu32p[0])
                                # token e+3 from slot B
                                t1p[0] = T.simd.vselr(brawp[0], ipat3[0])
                                t2p[0] = T.simd.vselr(crawp[0], ipat3[0])
                                if segmented:
                                    rstv[0] = T.simd.vdup(rst[e + 3], "float32")
                                    stp[0] = T.simd.vsel(
                                        zero,
                                        stp[0],
                                        T.simd.vcmps(rstv[0], T.float32(0.5), full, op="gt"),
                                    )
                                termp[0] = T.simd.vmul(duB[0], t1p[0], full)
                                expp[0] = T.simd.vexp(T.simd.vmul(dtB[0], avp[0], full), full)
                                T.simd.vmula(termp[0], expp[0], stp[0], full)
                                stp[0] = termp[0]
                                accp[0] = T.simd.vmul(stp[0], t2p[0], full)
                                if cg_first:
                                    accp[0] = T.simd.vcgadd(accp[0], full)
                                    for _ in range(nsteps - 3):
                                        accp[0] = T.simd.vcpadd(accp[0], full)
                                else:
                                    for _ in range(nsteps):
                                        accp[0] = T.simd.vcpadd(accp[0], full)
                                T.simd.vsts(y4[(e + 3) * ystride], accp[0], full)
                                # load the next group's B/C for the next iteration
                                brawp[0] = T.simd.vld(b32[e + 4, 0])
                                crawp[0] = T.simd.vld(c32[e + 4, 0])
                            T.simd.vsts(state_ub[0], stp[0], full)
                    else:
                        with T.SimdVF():
                            full = T.simd.pset(32)
                            iu = T.simd.alloc_local(1, idx_dtype)
                            iu32 = T.simd.alloc_local(1, "uint32")
                            ib = T.simd.alloc_local(1, "uint32")
                            acc = T.simd.alloc_local(1, "float32")
                            uv = T.simd.alloc_local(1, "float32")
                            dtv = T.simd.alloc_local(1, "float32")
                            dtu = T.simd.alloc_local(1, "float32")
                            t1 = T.simd.alloc_local(1, "float32")
                            t2 = T.simd.alloc_local(1, "float32")
                            st = T.simd.alloc_local(1, "float32")
                            term = T.simd.alloc_local(1, "float32")
                            isv = T.simd.alloc_local(1, "uint32")
                            av = T.simd.alloc_local(1, "float32")
                            biasv = T.simd.alloc_local(1, "float32")
                            dv = T.simd.alloc_local(1, "float32")
                            iu[0] = T.simd.vld(idx_u[0])
                            ipat = T.simd.alloc_local(1, "uint32")
                            ipat_b = T.simd.alloc_local(1, "uint32")
                            ipat_c = T.simd.alloc_local(1, "uint32")
                            ipat_d = T.simd.alloc_local(1, "uint32")
                            if segmented:
                                rstv = T.simd.alloc_local(1, "float32")
                                zero = T.simd.vdup(T.float32(0), "float32", full)
                            braw = T.simd.alloc_local(1, "float32")
                            craw = T.simd.alloc_local(1, "float32")
                            ipat[0] = T.simd.vld(idx_pat[0])
                            if bc4_ok:
                                ipat_b[0] = T.simd.vld(idx_patg[1, 0])
                                if group == 4:
                                    ipat_c[0] = T.simd.vld(idx_patg[2, 0])
                                    ipat_d[0] = T.simd.vld(idx_patg[3, 0])
                            isv[0] = T.simd.vld(idx_sel[0])
                            iu32[0] = T.simd.vld(idx_u32[0])
                            st[0] = T.simd.vld(state_ub[0])
                            av[0] = T.simd.vld(a_rep[0])
                            if bias:
                                biasv[0] = T.simd.vld(bias_rep[0])
                            if skip:
                                dv[0] = T.simd.vld(d_rep[0])
                            if bc4_ok:
                                # one 64-lane vld of b32/c32 covers `group` consecutive tokens
                                # (4 when dstate=16, 2 when dstate=32): the B/C load is reused
                                # across them and the per-token vselr picks its row -- 15 ->
                                # 13.5 vector instructions per token (15 at dstate=32).
                                for tk4 in T.serial(tile // group):
                                    braw[0] = T.simd.vld(b32[tk4 * group, 0])
                                    craw[0] = T.simd.vld(c32[tk4 * group, 0])
                                    # dt (= softplus(delta+bias)) and dt*u both arrive replicated
                                    # over the 16 state lanes as one fp32 gather each.
                                    dtv[0] = T.simd.vgather2(dtp[0, tk4 * group + 0], iu32[0])
                                    dtu[0] = T.simd.vgather2(dup[0, tk4 * group + 0], iu32[0])
                                    t1[0] = T.simd.vselr(braw[0], ipat[0])
                                    t2[0] = T.simd.vselr(craw[0], ipat[0])
                                    if segmented:
                                        # Bitwise select, not a 0 multiply: a restarted state may be
                                        # Inf/NaN and 0*Inf would leak NaN into the new sequence.
                                        rstv[0] = T.simd.vdup(rst[tk4 * group + 0], "float32")
                                        st[0] = T.simd.vsel(
                                            zero,
                                            st[0],
                                            T.simd.vcmps(rstv[0], T.float32(0.5), full, op="gt"),
                                        )
                                    # s = s * exp(dt*A) + dt*u*B
                                    if fma_ok:
                                        # dst = term + exp*st in one fused vmula (1-op chain)
                                        term[0] = T.simd.vmul(dtu[0], t1[0], full)
                                        T.simd.vmula(
                                            term[0],
                                            T.simd.vexp(T.simd.vmul(dtv[0], av[0], full), full),
                                            st[0],
                                            full,
                                        )
                                        st[0] = term[0]
                                    else:
                                        st[0] = T.simd.vadd(
                                            T.simd.vmul(
                                                T.simd.vexp(T.simd.vmul(dtv[0], av[0], full), full),
                                                st[0],
                                                full,
                                            ),
                                            T.simd.vmul(dtu[0], t1[0], full),
                                            full,
                                        )
                                    acc[0] = T.simd.vmul(st[0], t2[0], full)
                                    if cg_first:
                                        acc[0] = T.simd.vcgadd(acc[0], full)
                                        for _ in range(nsteps - 3):
                                            acc[0] = T.simd.vcpadd(acc[0], full)
                                    else:
                                        for _ in range(nsteps):
                                            acc[0] = T.simd.vcpadd(acc[0], full)
                                    T.simd.vsts(y4[(tk4 * group + 0) * ystride], acc[0], full)
                                    # dt (= softplus(delta+bias)) and dt*u both arrive replicated
                                    # over the 16 state lanes as one fp32 gather each.
                                    dtv[0] = T.simd.vgather2(dtp[0, tk4 * group + 1], iu32[0])
                                    dtu[0] = T.simd.vgather2(dup[0, tk4 * group + 1], iu32[0])
                                    t1[0] = T.simd.vselr(braw[0], ipat_b[0])
                                    t2[0] = T.simd.vselr(craw[0], ipat_b[0])
                                    if segmented:
                                        # Bitwise select, not a 0 multiply: a restarted state may be
                                        # Inf/NaN and 0*Inf would leak NaN into the new sequence.
                                        rstv[0] = T.simd.vdup(rst[tk4 * group + 1], "float32")
                                        st[0] = T.simd.vsel(
                                            zero,
                                            st[0],
                                            T.simd.vcmps(rstv[0], T.float32(0.5), full, op="gt"),
                                        )
                                    # s = s * exp(dt*A) + dt*u*B
                                    if fma_ok:
                                        # dst = term + exp*st in one fused vmula (1-op chain)
                                        term[0] = T.simd.vmul(dtu[0], t1[0], full)
                                        T.simd.vmula(
                                            term[0],
                                            T.simd.vexp(T.simd.vmul(dtv[0], av[0], full), full),
                                            st[0],
                                            full,
                                        )
                                        st[0] = term[0]
                                    else:
                                        st[0] = T.simd.vadd(
                                            T.simd.vmul(
                                                T.simd.vexp(T.simd.vmul(dtv[0], av[0], full), full),
                                                st[0],
                                                full,
                                            ),
                                            T.simd.vmul(dtu[0], t1[0], full),
                                            full,
                                        )
                                    acc[0] = T.simd.vmul(st[0], t2[0], full)
                                    if cg_first:
                                        acc[0] = T.simd.vcgadd(acc[0], full)
                                        for _ in range(nsteps - 3):
                                            acc[0] = T.simd.vcpadd(acc[0], full)
                                    else:
                                        for _ in range(nsteps):
                                            acc[0] = T.simd.vcpadd(acc[0], full)
                                    T.simd.vsts(y4[(tk4 * group + 1) * ystride], acc[0], full)
                                    if group == 4:
                                        # dt (= softplus(delta+bias)) and dt*u both arrive replicated
                                        # over the 16 state lanes as one fp32 gather each.
                                        dtv[0] = T.simd.vgather2(dtp[0, tk4 * group + 2], iu32[0])
                                        dtu[0] = T.simd.vgather2(dup[0, tk4 * group + 2], iu32[0])
                                        t1[0] = T.simd.vselr(braw[0], ipat_c[0])
                                        t2[0] = T.simd.vselr(craw[0], ipat_c[0])
                                        if segmented:
                                            # Bitwise select, not a 0 multiply: a restarted state may be
                                            # Inf/NaN and 0*Inf would leak NaN into the new sequence.
                                            rstv[0] = T.simd.vdup(rst[tk4 * group + 2], "float32")
                                            st[0] = T.simd.vsel(
                                                zero,
                                                st[0],
                                                T.simd.vcmps(rstv[0], T.float32(0.5), full, op="gt"),
                                            )
                                        # s = s * exp(dt*A) + dt*u*B
                                        st[0] = T.simd.vadd(
                                            T.simd.vmul(
                                                T.simd.vexp(T.simd.vmul(dtv[0], av[0], full), full),
                                                st[0],
                                                full,
                                            ),
                                            T.simd.vmul(dtu[0], t1[0], full),
                                            full,
                                        )
                                        acc[0] = T.simd.vmul(st[0], t2[0], full)
                                        if cg_first:
                                            acc[0] = T.simd.vcgadd(acc[0], full)
                                            for _ in range(nsteps - 3):
                                                acc[0] = T.simd.vcpadd(acc[0], full)
                                        else:
                                            for _ in range(nsteps):
                                                acc[0] = T.simd.vcpadd(acc[0], full)
                                        T.simd.vsts(y4[(tk4 * group + 2) * ystride], acc[0], full)
                                        # dt (= softplus(delta+bias)) and dt*u both arrive replicated
                                        # over the 16 state lanes as one fp32 gather each.
                                        dtv[0] = T.simd.vgather2(dtp[0, tk4 * group + 3], iu32[0])
                                        dtu[0] = T.simd.vgather2(dup[0, tk4 * group + 3], iu32[0])
                                        t1[0] = T.simd.vselr(braw[0], ipat_d[0])
                                        t2[0] = T.simd.vselr(craw[0], ipat_d[0])
                                        if segmented:
                                            # Bitwise select, not a 0 multiply: a restarted state may be
                                            # Inf/NaN and 0*Inf would leak NaN into the new sequence.
                                            rstv[0] = T.simd.vdup(rst[tk4 * group + 3], "float32")
                                            st[0] = T.simd.vsel(
                                                zero,
                                                st[0],
                                                T.simd.vcmps(rstv[0], T.float32(0.5), full, op="gt"),
                                            )
                                        # s = s * exp(dt*A) + dt*u*B
                                        st[0] = T.simd.vadd(
                                            T.simd.vmul(
                                                T.simd.vexp(T.simd.vmul(dtv[0], av[0], full), full),
                                                st[0],
                                                full,
                                            ),
                                            T.simd.vmul(dtu[0], t1[0], full),
                                            full,
                                        )
                                        acc[0] = T.simd.vmul(st[0], t2[0], full)
                                        if cg_first:
                                            acc[0] = T.simd.vcgadd(acc[0], full)
                                            for _ in range(nsteps - 3):
                                                acc[0] = T.simd.vcpadd(acc[0], full)
                                        else:
                                            for _ in range(nsteps):
                                                acc[0] = T.simd.vcpadd(acc[0], full)
                                        T.simd.vsts(y4[(tk4 * group + 3) * ystride], acc[0], full)
                            else:
                                for tk in T.serial(tile):
                                    # dt (= softplus(delta+bias)) and dt*u both arrive replicated
                                    # over the 16 state lanes as one fp32 gather each.
                                    dtv[0] = T.simd.vgather2(dtp[0, tk], iu32[0])
                                    dtu[0] = T.simd.vgather2(dup[0, tk], iu32[0])
                                    braw[0] = T.simd.vld(b32[tk, 0])
                                    craw[0] = T.simd.vld(c32[tk, 0])
                                    t1[0] = T.simd.vselr(braw[0], ipat[0])
                                    t2[0] = T.simd.vselr(craw[0], ipat[0])
                                    if segmented:
                                        # Bitwise select, not a 0 multiply: a restarted state may be
                                        # Inf/NaN and 0*Inf would leak NaN into the new sequence.
                                        rstv[0] = T.simd.vdup(rst[tk], "float32")
                                        st[0] = T.simd.vsel(
                                            zero,
                                            st[0],
                                            T.simd.vcmps(rstv[0], T.float32(0.5), full, op="gt"),
                                        )
                                    # s = s * exp(dt*A) + dt*u*B
                                    if fma_ok:
                                        # dst = term + exp*st in one fused vmula (1-op chain)
                                        term[0] = T.simd.vmul(dtu[0], t1[0], full)
                                        T.simd.vmula(
                                            term[0],
                                            T.simd.vexp(T.simd.vmul(dtv[0], av[0], full), full),
                                            st[0],
                                            full,
                                        )
                                        st[0] = term[0]
                                    else:
                                        st[0] = T.simd.vadd(
                                            T.simd.vmul(
                                                T.simd.vexp(T.simd.vmul(dtv[0], av[0], full), full),
                                                st[0],
                                                full,
                                            ),
                                            T.simd.vmul(dtu[0], t1[0], full),
                                            full,
                                        )
                                    acc[0] = T.simd.vmul(st[0], t2[0], full)
                                    if cg_first:
                                        acc[0] = T.simd.vcgadd(acc[0], full)
                                        for _ in range(nsteps - 3):
                                            acc[0] = T.simd.vcpadd(acc[0], full)
                                    else:
                                        for _ in range(nsteps):
                                            acc[0] = T.simd.vcpadd(acc[0], full)
                                    T.simd.vsts(y4[tk * ystride], acc[0], full)
                            T.simd.vsts(state_ub[0], st[0], full)
    
                    with T.SimdVF():
                        m32 = T.simd.pset(32)
                        iy = T.simd.vld(idx_y4[0])
                        for j in range(ch * tile // 64):
                            c = j // (tile // 64)
                            i0 = (j % (tile // 64)) * 64
                            yv = T.simd.vgather2(y4[i0 * ystride + c], iy)
                            if skip:
                                dv = T.simd.vld(d_c[c], dist="BRC_B32")
                                if wide:
                                    uF = T.simd.vld(u_st[c, i0])
                                else:
                                    uF = T.simd.vcvt(
                                        T.simd.vld(u_st[c, i0], dist="UNPK_B16"), "float32", part=0
                                    )
                                yv = T.simd.vadd(yv, T.simd.vmul(dv, uF, m32), m32)
                            if gate:
                                yv = T.simd.vmul(yv, T.simd.vld(gp[c, i0]), m32)
                            if wide:
                                T.simd.vsts(y_tr[c, i0], yv, m32)
                            else:
                                T.simd.vsts(
                                    y_tr[c, i0], T.simd.vcvt(yv, dtype), m32, dist="PK_B32"
                                )
                    T.copy(y_tr[0:ch, 0:tile], Y[b, d0 : d0 + ch, tok : tok + tile])

                with T.SimtVF(threads=_SIMT_THREADS):
                    for i in T.Parallel(lanes):
                        Final[b, d0 + i // states, i % states] = state_ub[i]

    return tilelang.compile(main, target="ascend", out_idx=[10, 11])


class AscendSelectiveScanV4jsKernel(Kernel, SelectiveScanFwdInterface):
    """v4j: v4g with the per-token softplus/skip/gate chains hoisted out of the token loop.

    The census of v4g's generated token loop is 33 vector instructions and *four* gathers,
    not the 28/three the previous note claims: the `dt` softplus chain (bias add + vmins,
    vexp, vadds, vln, vcmps, vsel) was still recomputed per token although the preprocessing
    pass writes `dtp` (it was dead code), plus a leftover `vcvt(vgather2(z_st))` whose result
    is overwritten by the gate gather one line later.  This version reads the preprocessed
    `dtp` / `dup = dtp*u` with one gather each, and moves the `D*u` skip and the `silu`
    gate into the existing per-window y pass, leaving 15 instructions / 2 gathers per token.
    """

    devices = frozenset({"npu"})
    preferred_over = frozenset(
        {"ascend", "ascend-v2", "ascend-v4", "ascend-v4b", "ascend-v4g", "ascend-v4j"}
    )

    @classmethod
    def refusal(cls, call):
        if not _v4j_simd():
            return "TILEOPS_SS_V4J_SIMD is off; v4j serves"
        if call.has_seq_idx and not _v4j_packed_simd():
            return "v4js packed path needs TILEOPS_SS_V4J_PACKED_SIMD=1; v4j serves"
        if _legacy_forced():
            return "TILEOPS_SS_LEGACY forces the pre-v4 path"
        if _v4g_disabled():
            return "TILEOPS_SS_NO_V4G keeps v4b for the A/B"
        if _v4b_disabled():
            return "TILEOPS_SS_NO_V4B keeps the earlier v4 path for the A/B"
        if call.has_seq_idx and not _v4j_packed():
            return "v4b's packed-sequence reset is unverified; v2 serves it"
        if not call.softplus:
            return "v4b's no-softplus path is unverified; v2 serves it"
        if call.dstate > (32 if _v4j_wide() else 16):
            return f"v4b packs states x {_CH} channels into 64 lanes, got dstate={call.dstate}"
        if call.seqlen % _TOKEN_TILE:
            return f"v4b walks {_TOKEN_TILE} tokens per DMA window, got seqlen={call.seqlen}"
        channels = 64 // call.dstate if call.dstate > 16 else _CH
        if call.dim % channels:
            return f"v4b keeps {channels} channels per block, got dim={call.dim}"
        if (call.dim // call.groups) % channels:
            return f"v4b keeps a block inside one state group, got {call.dim // call.groups}"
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
            _v4j_bc4(),
            _v4j_fma(),
            _v4j_pipe(),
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


register_kernel_type("SelectiveScanFwdOp", "ascend-v4js", AscendSelectiveScanV4jsKernel)
