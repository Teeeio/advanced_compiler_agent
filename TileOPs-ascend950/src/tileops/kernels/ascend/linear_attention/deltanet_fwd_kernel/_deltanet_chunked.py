"""Chunked ungated DeltaNet prefill on Ascend 950PR: fused prepare + state scan.

Two kernels cover the whole prefill contract (dense or packed-varlen, bf16/fp16,
optional in-kernel Q/K L2 normalization, optional initial state, arbitrary lengths):

``prepare``  one job per (64-token chunk, head).  It builds the chunk's causal
             Gram / attention tiles on the Cube unit (the two AIV sub-blocks run two
             independent jobs that share one block-diagonal gemm), solves
             ``A = (I + L)^-1`` with a SIMD forward substitution (one 64-lane vector
             per row), and computes ``W = A (beta * K)``, ``U = A (beta * V)`` on the
             Cube unit.  It writes W, U, QE = scale * Q, KE = K, Att = tril(Q K^T).

``scan``     one job per (sequence, head, 64-column value tile).  The fp32 state is
             resident in the two AIVs' UB for the whole walk (each AIV owns half the
             key rows), read once from the initial state and written once as the final
             state.  Per chunk: W @ S and QE @ S give the residual and the readout,
             Att @ residual gives the intra-chunk output, and KE^T @ residual advances
             S in place.
"""

import functools

import tilelang
import tilelang.ascend.language as T
import torch

L2NORM_EPS = 1e-6


def _geometry(C, offsets):
    starts = tuple(offsets[:-1])
    ends = tuple(offsets[1:])
    counts = tuple((e - s + C - 1) // C for s, e in zip(starts, ends, strict=True))
    cumulative = [0]
    for n in counts:
        cumulative.append(cumulative[-1] + n)
    return starts, ends, counts, tuple(cumulative)


def _sequence(chunk, cumulative):
    result = T.int32(len(cumulative) - 2)
    for i in range(len(cumulative) - 3, -1, -1):
        result = T.if_then_else(chunk < cumulative[i + 1], T.int32(i), result)
    return result


def _pick(index, values):
    result = T.int32(values[-1])
    for i in range(len(values) - 2, -1, -1):
        result = T.if_then_else(index == i, T.int32(values[i]), result)
    return result


@functools.lru_cache(maxsize=64)
def prepare(heads, dim, dtype, scale, l2norm, offsets, C=64):
    starts, ends, counts, cumulative = _geometry(C, offsets)
    total_tokens = offsets[-1]
    J = cumulative[-1] * heads
    grid = min(28, max(1, (J + 1) // 2))
    K = dim
    V = dim
    twoC = 2 * C
    scale_v = float(scale)

    @T.prim_func
    def main(
        Q: T.Tensor((1, total_tokens, heads, K), dtype),
        KK: T.Tensor((1, total_tokens, heads, K), dtype),
        VV: T.Tensor((1, total_tokens, heads, V), dtype),
        Beta: T.Tensor((1, total_tokens, heads), dtype),
        W: T.Tensor((J, C, K), dtype),
        U: T.Tensor((J, C, V), dtype),
        QE: T.Tensor((J, C, K), dtype),
        KE: T.Tensor((J, C, K), dtype),
        Att: T.Tensor((J, C, C), dtype),
    ):
        with T.MixedKernel(grid) as (bx, sid):
            T.annotate_unlimit_memory("shared")
            q16 = T.alloc_shared((C, K), dtype)
            k16 = T.alloc_shared((C, K), dtype)
            v16 = T.alloc_shared((C, V), dtype)
            att_out = T.alloc_shared((C, C), dtype)
            beta = T.alloc_shared((C,), "float32")
            rowmask = T.alloc_shared((C,), "float32")
            inv = T.alloc_shared((C, 2), "float32")
            gram_pair = T.alloc_shared((C, twoC), "float32")
            inv_pair = T.alloc_shared((C, twoC), dtype)
            if K == twoC:
                sol = gram_pair
            else:
                sol = T.alloc_shared((C, K), "float32")
            left1 = T.alloc_l1((twoC, K), dtype)
            right1 = T.alloc_l1((twoC, K), dtype)
            inverse1 = T.alloc_l1((twoC, twoC), dtype)
            left0 = T.alloc_l0a((twoC, K), dtype)
            inverse0 = T.alloc_l0a((twoC, twoC), dtype)
            right0 = T.alloc_l0b((K, twoC), dtype)
            rhs0 = T.alloc_l0b((twoC, K), dtype)
            product0 = T.alloc_l0c((twoC, twoC), "float32")
            solved0 = T.alloc_l0c((twoC, K), "float32")

            for step in T.serial((J + 2 * grid - 1) // (2 * grid)):
                job = step * (2 * grid) + bx * 2 + sid
                chunk = job // heads
                seq = _sequence(chunk, cumulative)
                n = chunk - _pick(seq, cumulative[:-1])
                first = _pick(seq, starts)
                last = _pick(seq, ends)
                h = job % heads
                row0 = first + n * C
                valid_tokens = T.min(C, last - row0)
                if job < J:
                    T.copy(Q[0, row0 : row0 + valid_tokens, h, 0:K], q16[:valid_tokens, :])
                    T.copy(KK[0, row0 : row0 + valid_tokens, h, 0:K], k16[:valid_tokens, :])
                    T.copy(VV[0, row0 : row0 + valid_tokens, h, 0:V], v16[:valid_tokens, :])
                with T.SimtVF(threads=64):
                    for t in T.Parallel(C):
                        rowmask[t] = T.if_then_else(
                            job < J and row0 + t < last, T.float32(1), T.float32(0)
                        )
                        beta[t] = T.float32(0)
                        if job < J and row0 + t < last:
                            beta[t] = T.cast(Beta[0, row0 + t, h], "float32")
                if l2norm:
                    with T.SimdVF():
                        full = T.simd.pset(32)
                        zf = T.simd.vdup(T.float32(0), "float32", full)
                        for t in T.serial(C):
                            fm = T.simd.vld(rowmask[t], dist="BRC_B32")
                            ok = T.simd.vcmps(fm, T.float32(0), full, op="gt")
                            for part in T.serial(K // 64):
                                xq = T.simd.vcvt(
                                    T.simd.vld(q16[t, part * 64], dist="UNPK_B16"),
                                    "float32",
                                    full,
                                    part=0,
                                )
                                xq = T.simd.vsel(xq, zf, ok)
                                T.simd.vsts(
                                    q16[t, part * 64],
                                    T.simd.vcvt(xq, dtype, full, sat=False),
                                    full,
                                    dist="PK_B32",
                                )
                                xk = T.simd.vcvt(
                                    T.simd.vld(k16[t, part * 64], dist="UNPK_B16"),
                                    "float32",
                                    full,
                                    part=0,
                                )
                                xk = T.simd.vsel(xk, zf, ok)
                                T.simd.vsts(
                                    k16[t, part * 64],
                                    T.simd.vcvt(xk, dtype, full, sat=False),
                                    full,
                                    dist="PK_B32",
                                )
                                xv = T.simd.vcvt(
                                    T.simd.vld(v16[t, part * 64], dist="UNPK_B16"),
                                    "float32",
                                    full,
                                    part=0,
                                )
                                xv = T.simd.vsel(xv, zf, ok)
                                T.simd.vsts(
                                    v16[t, part * 64],
                                    T.simd.vcvt(xv, dtype, full, sat=False),
                                    full,
                                    dist="PK_B32",
                                )
                    with T.SimdVF():
                        full = T.simd.pset(32)
                        one = T.simd.pset(32, "PAT_VL1")
                        for t in T.serial(C):
                            sq = T.simd.alloc_local(1, "float32")
                            sk = T.simd.alloc_local(1, "float32")
                            sq[0] = T.simd.vdup(T.float32(0), "float32", full)
                            sk[0] = T.simd.vdup(T.float32(0), "float32", full)
                            for part in T.serial(K // 64):
                                qv = T.simd.vcvt(
                                    T.simd.vld(q16[t, part * 64], dist="UNPK_B16"),
                                    "float32",
                                    full,
                                    part=0,
                                )
                                kv = T.simd.vcvt(
                                    T.simd.vld(k16[t, part * 64], dist="UNPK_B16"),
                                    "float32",
                                    full,
                                    part=0,
                                )
                                sq[0] = T.simd.vadd(sq[0], T.simd.vmul(qv, qv, full), full)
                                sk[0] = T.simd.vadd(sk[0], T.simd.vmul(kv, kv, full), full)
                            T.simd.vsts(inv[t, 0], T.simd.vcadd(sq[0], full), one, dist="ONEPT_B32")
                            T.simd.vsts(inv[t, 1], T.simd.vcadd(sk[0], full), one, dist="ONEPT_B32")
                    with T.SimtVF(threads=32):
                        for t in T.Parallel(C):
                            inv[t, 0] = T.rsqrt(inv[t, 0] + L2NORM_EPS)
                            inv[t, 1] = T.rsqrt(inv[t, 1] + L2NORM_EPS)
                    with T.SimdVF():
                        full = T.simd.pset(32)
                        for t in T.serial(C):
                            rq = T.simd.vmuls(
                                T.simd.vld(inv[t, 0], dist="BRC_B32"), T.float32(scale_v), full
                            )
                            rk = T.simd.vld(inv[t, 1], dist="BRC_B32")
                            for part in T.serial(K // 64):
                                xq = T.simd.vcvt(
                                    T.simd.vld(q16[t, part * 64], dist="UNPK_B16"),
                                    "float32",
                                    full,
                                    part=0,
                                )
                                xk = T.simd.vcvt(
                                    T.simd.vld(k16[t, part * 64], dist="UNPK_B16"),
                                    "float32",
                                    full,
                                    part=0,
                                )
                                T.simd.vsts(
                                    q16[t, part * 64],
                                    T.simd.vcvt(T.simd.vmul(xq, rq, full), dtype, full, sat=False),
                                    full,
                                    dist="PK_B32",
                                )
                                T.simd.vsts(
                                    k16[t, part * 64],
                                    T.simd.vcvt(T.simd.vmul(xk, rk, full), dtype, full, sat=False),
                                    full,
                                    dist="PK_B32",
                                )
                else:
                    with T.SimdVF():
                        full = T.simd.pset(32)
                        zf = T.simd.vdup(T.float32(0), "float32", full)
                        for t in T.serial(C):
                            fm = T.simd.vld(rowmask[t], dist="BRC_B32")
                            ok = T.simd.vcmps(fm, T.float32(0), full, op="gt")
                            for part in T.serial(K // 64):
                                xq = T.simd.vcvt(
                                    T.simd.vld(q16[t, part * 64], dist="UNPK_B16"),
                                    "float32",
                                    full,
                                    part=0,
                                )
                                xq = T.simd.vsel(
                                    T.simd.vmuls(xq, T.float32(scale_v), full), zf, ok
                                )
                                T.simd.vsts(
                                    q16[t, part * 64],
                                    T.simd.vcvt(xq, dtype, full, sat=False),
                                    full,
                                    dist="PK_B32",
                                )
                                xk = T.simd.vcvt(
                                    T.simd.vld(k16[t, part * 64], dist="UNPK_B16"),
                                    "float32",
                                    full,
                                    part=0,
                                )
                                xk = T.simd.vsel(xk, zf, ok)
                                T.simd.vsts(
                                    k16[t, part * 64],
                                    T.simd.vcvt(xk, dtype, full, sat=False),
                                    full,
                                    dist="PK_B32",
                                )
                                xv = T.simd.vcvt(
                                    T.simd.vld(v16[t, part * 64], dist="UNPK_B16"),
                                    "float32",
                                    full,
                                    part=0,
                                )
                                xv = T.simd.vsel(xv, zf, ok)
                                T.simd.vsts(
                                    v16[t, part * 64],
                                    T.simd.vcvt(xv, dtype, full, sat=False),
                                    full,
                                    dist="PK_B32",
                                )
                # QE = scale Q and KE = K are stored before K is scaled by beta.
                if job < J:
                    T.copy(q16, QE[job, :, :])
                    T.copy(k16, KE[job, :, :])
                # Gram = K K^T on the Cube unit; the two AIVs' jobs stack along rows.
                T.dual_copy(k16, left1)
                T.copy(left1, left0)
                T.dual_copy(k16, right1)
                T.copy(right1, right0, transpose=True)
                T.gemm(left0, right0, product0, clear_accum=True)
                T.dual_copy(product0, gram_pair)
                # A = (I + L)^-1 by forward substitution, one 64-lane vector per row.
                # The Gram rows live in gram_pair[:, sid*C : sid*C+C]; each row is
                # overwritten in place by its inverse row after its L values are read.
                with T.SimdVF():
                    full = T.simd.pset(32)
                    zero = T.simd.vdup(T.float32(0), "float32", full)
                    onev = T.simd.vdup(T.float32(1), "float32", full)
                    acc = T.simd.alloc_local(1, "float32")
                    for t in T.serial(C):
                        m_le = T.simd.update_mask(t + 1, 32)
                        m_lt = T.simd.update_mask(t, 32)
                        acc[0] = T.simd.vsel(onev, zero, m_le)
                        acc[0] = T.simd.vsel(zero, acc[0], m_lt)
                        bt = T.simd.vld(beta[t], dist="BRC_B32")
                        for j in T.serial(t):
                            gj = T.simd.vld(gram_pair[t, sid * C + j], dist="BRC_B32")
                            gv = T.simd.vmul(gj, bt, full)
                            prev = T.simd.vld(gram_pair[j, sid * C])
                            acc[0] = T.simd.vsub(acc[0], T.simd.vmul(gv, prev, full), full)
                        T.simd.vsts(gram_pair[t, sid * C], acc[0], full)
                        T.simd.mem_bar("VST_VLD")
                with T.SimdVF():
                    full = T.simd.pset(32)
                    zf = T.simd.vdup(T.float32(0), "float32", full)
                    z16 = T.simd.vcvt(zf, dtype, full, sat=False)
                    for t in T.serial(C):
                        for part in T.serial(twoC // 64):
                            T.simd.vsts(inv_pair[t, part * 64], z16, full, dist="PK_B32")
                        av = T.simd.vld(gram_pair[t, sid * C])
                        T.simd.vsts(
                            inv_pair[t, sid * C],
                            T.simd.vcvt(av, dtype, full, sat=False),
                            full,
                            dist="PK_B32",
                        )
                # Att = Q K^T on the same right operand (K^T); overwrites gram_pair.
                T.dual_copy(q16, left1)
                T.copy(left1, left0)
                T.gemm(left0, right0, product0, clear_accum=True)
                T.dual_copy(product0, gram_pair)
                with T.SimdVF():
                    full = T.simd.pset(32)
                    zf = T.simd.vdup(T.float32(0), "float32", full)
                    for t in T.serial(C):
                        m_le = T.simd.update_mask(t + 1, 32)
                        av = T.simd.vld(gram_pair[t, sid * C])
                        av = T.simd.vsel(av, zf, m_le)
                        T.simd.vsts(
                            att_out[t, 0],
                            T.simd.vcvt(av, dtype, full, sat=False),
                            full,
                            dist="PK_B32",
                        )
                        bt = T.simd.vld(beta[t], dist="BRC_B32")
                        for part in T.serial(K // 64):
                            xk = T.simd.vcvt(
                                T.simd.vld(k16[t, part * 64], dist="UNPK_B16"),
                                "float32",
                                full,
                                part=0,
                            )
                            T.simd.vsts(
                                k16[t, part * 64],
                                T.simd.vcvt(T.simd.vmul(xk, bt, full), dtype, full, sat=False),
                                full,
                                dist="PK_B32",
                            )
                            xv = T.simd.vcvt(
                                T.simd.vld(v16[t, part * 64], dist="UNPK_B16"),
                                "float32",
                                full,
                                part=0,
                            )
                            T.simd.vsts(
                                v16[t, part * 64],
                                T.simd.vcvt(T.simd.vmul(xv, bt, full), dtype, full, sat=False),
                                full,
                                dist="PK_B32",
                            )
                if job < J:
                    T.copy(att_out, Att[job, :, :])
                # W = A (beta K) and U = A (beta V), two jobs per block-diagonal gemm.
                T.dual_copy(inv_pair, inverse1)
                T.copy(inverse1, inverse0)
                T.dual_copy(k16, right1)
                T.copy(right1, rhs0)
                T.gemm(inverse0, rhs0, solved0, clear_accum=True)
                T.dual_copy(solved0, sol)
                with T.SimdVF():
                    full = T.simd.pset(32)
                    for t in T.serial(C):
                        for part in T.serial(K // 64):
                            T.simd.vsts(
                                k16[t, part * 64],
                                T.simd.vcvt(
                                    T.simd.vld(sol[t, part * 64]), dtype, full, sat=False
                                ),
                                full,
                                dist="PK_B32",
                            )
                if job < J:
                    T.copy(k16, W[job, :, :])
                T.dual_copy(v16, right1)
                T.copy(right1, rhs0)
                T.gemm(inverse0, rhs0, solved0, clear_accum=True)
                T.dual_copy(solved0, sol)
                with T.SimdVF():
                    full = T.simd.pset(32)
                    for t in T.serial(C):
                        for part in T.serial(V // 64):
                            T.simd.vsts(
                                v16[t, part * 64],
                                T.simd.vcvt(
                                    T.simd.vld(sol[t, part * 64]), dtype, full, sat=False
                                ),
                                full,
                                dist="PK_B32",
                            )
                if job < J:
                    T.copy(v16, U[job, :, :])

    return tilelang.compile(main, target="ascend", out_idx=[4, 5, 6, 7, 8])


@functools.lru_cache(maxsize=64)
def scan(heads, dim, dtype, initial, offsets, C=64):
    VT = min(128, dim)
    starts, ends, counts, cumulative = _geometry(C, offsets)
    total_tokens = offsets[-1]
    NS = len(starts)
    K = dim
    V = dim
    J = cumulative[-1] * heads
    tiles = V // VT
    jobs = NS * heads * tiles
    grid = min(28, max(1, jobs))
    R = K // 2
    RC = C // 2
    state_shape = (NS, heads, K, V)

    @T.prim_func
    def main(
        W: T.Tensor((J, C, K), dtype),
        U: T.Tensor((J, C, V), dtype),
        QE: T.Tensor((J, C, K), dtype),
        KE: T.Tensor((J, C, K), dtype),
        Att: T.Tensor((J, C, C), dtype),
        H0: T.Tensor(state_shape, "float32"),
        O: T.Tensor((1, total_tokens, heads, V), dtype),
        HT: T.Tensor(state_shape, "float32"),
    ):
        with T.MixedKernel(grid) as (bx, sid):
            state = T.alloc_shared((R, VT), "float32")
            native = T.alloc_shared((R, VT), dtype)
            projection = T.alloc_shared((RC, VT), "float32")
            readout = T.alloc_shared((RC, VT), "float32")
            u = T.alloc_shared((RC, VT), dtype)
            residual = T.alloc_shared((RC, VT), dtype)
            intra = T.alloc_shared((RC, VT), "float32")
            update = T.alloc_shared((R, VT), "float32")
            o_out = T.alloc_shared((RC, VT), dtype)
            nloc = T.alloc_local((1,), "int32")
            roff = T.alloc_local((1,), "int32")
            h1 = T.alloc_l1((K, VT), dtype)
            w1 = T.alloc_l1((C, K), dtype)
            k1 = T.alloc_l1((K, C), dtype)
            r1 = T.alloc_l1((C, VT), dtype)
            at1 = T.alloc_l1((C, C), dtype)
            wa = T.alloc_l0a((C, K), dtype)
            hb = T.alloc_l0b((K, VT), dtype)
            ka = T.alloc_l0a((K, C), dtype)
            rb = T.alloc_l0b((C, VT), dtype)
            ata = T.alloc_l0a((C, C), dtype)
            p0 = T.alloc_l0c((C, VT), "float32")
            s0 = T.alloc_l0c((K, VT), "float32")
            for step in T.serial(T.ceildiv(jobs, grid)):
                job = step * grid + bx
                if job < jobs:
                    seq = job // (heads * tiles)
                    h = job // tiles % heads
                    col = job % tiles * VT
                    first = _pick(seq, starts)
                    last = _pick(seq, ends)
                    count = _pick(seq, counts)
                    chunk_start = _pick(seq, cumulative[:-1])
                    if initial:
                        T.dual_copy(H0[seq, h, :, col : col + VT], state)
                    else:
                        with T.SimdVF():
                            full = T.simd.pset(32)
                            zero = T.simd.vdup(T.float32(0), "float32", full)
                            for i in T.serial(R):
                                for part in T.serial(VT // 64):
                                    T.simd.vsts(state[i, part * 64], zero, full)
                    for n in T.Pipelined(count, num_stages=2):
                        j = (chunk_start + n) * heads + h
                        with T.SimdVF():
                            full = T.simd.pset(32)
                            for i in T.serial(R):
                                for part in T.serial(VT // 64):
                                    value = T.simd.vld(state[i, part * 64])
                                    narrow = T.simd.vcvt(value, dtype, full, sat=False)
                                    T.simd.vsts(
                                        native[i, part * 64], narrow, full, dist="PK_B32"
                                    )
                        T.dual_copy(native, h1)
                        T.copy(h1, hb)
                        T.copy(W[j, :, :], w1)
                        T.copy(w1, wa)
                        T.gemm(wa, hb, p0, clear_accum=True)
                        T.dual_copy(p0, projection)
                        T.copy(QE[j, :, :], w1)
                        T.copy(w1, wa)
                        T.gemm(wa, hb, p0, clear_accum=True)
                        T.dual_copy(p0, readout)
                        T.dual_copy(U[j, :, col : col + VT], u)
                        with T.SimdVF():
                            full = T.simd.pset(32)
                            for i in T.serial(RC):
                                for part in T.serial(VT // 64):
                                    uv = T.simd.vcvt(
                                        T.simd.vld(u[i, part * 64], dist="UNPK_B16"),
                                        "float32",
                                        full,
                                        part=0,
                                    )
                                    pv = T.simd.vld(projection[i, part * 64])
                                    value = T.simd.vsub(uv, pv, full)
                                    narrow = T.simd.vcvt(value, dtype, full, sat=False)
                                    T.simd.vsts(
                                        residual[i, part * 64], narrow, full, dist="PK_B32"
                                    )
                        T.dual_copy(residual, r1)
                        T.copy(r1, rb)
                        T.copy(Att[j, :, :], at1)
                        T.copy(at1, ata)
                        T.gemm(ata, rb, p0, clear_accum=True)
                        T.dual_copy(p0, intra)
                        with T.SimdVF():
                            full = T.simd.pset(32)
                            for i in T.serial(RC):
                                for part in T.serial(VT // 64):
                                    ro = T.simd.vld(readout[i, part * 64])
                                    iv = T.simd.vld(intra[i, part * 64])
                                    T.simd.vsts(
                                        o_out[i, part * 64],
                                        T.simd.vcvt(
                                            T.simd.vadd(ro, iv, full), dtype, full, sat=False
                                        ),
                                        full,
                                        dist="PK_B32",
                                    )
                        roff[0] = first + n * C + sid * RC
                        nloc[0] = T.max(0, T.min(RC, last - roff[0]))
                        if nloc[0] > 0:
                            T.copy(
                                o_out[: nloc[0], :],
                                O[0, roff[0] : roff[0] + nloc[0], h, col : col + VT],
                            )
                        T.copy(KE[j, :, :], k1, transpose=True)
                        T.copy(k1, ka)
                        T.gemm(ka, rb, s0, clear_accum=True)
                        T.dual_copy(s0, update)
                        with T.SimdVF():
                            full = T.simd.pset(32)
                            for i in T.serial(R):
                                for part in T.serial(VT // 64):
                                    sv = T.simd.vld(state[i, part * 64])
                                    uv2 = T.simd.vld(update[i, part * 64])
                                    T.simd.vsts(
                                        state[i, part * 64],
                                        T.simd.vadd(sv, uv2, full),
                                        full,
                                    )
                    T.dual_copy(state, HT[seq, h, :, col : col + VT])

    return tilelang.compile(main, target="ascend", out_idx=[6, 7])


def run(kernel, q, k, v, beta, initial_state, cu_seqlens, cu_seqlens_cpu):
    batch, seq_len, heads, dim = q.shape
    if cu_seqlens is None:
        offsets = tuple(i * seq_len for i in range(batch + 1))
    else:
        src = cu_seqlens_cpu if cu_seqlens_cpu is not None else cu_seqlens.detach().cpu()
        offsets = tuple(int(x) for x in src.tolist())
    total = offsets[-1]
    ns = len(offsets) - 1
    dtype = str(q.dtype).removeprefix("torch.")
    qf = q.reshape(1, total, heads, dim)
    kf = k.reshape(1, total, heads, dim)
    vf = v.reshape(1, total, heads, v.shape[-1])
    bf = beta.reshape(1, total, heads)
    if initial_state is None:
        h0 = torch.empty((ns, heads, dim, dim), dtype=torch.float32, device=q.device)
        has_initial = False
    else:
        h0 = initial_state.contiguous()
        has_initial = True
    prep = prepare(heads, dim, dtype, float(kernel.scale), bool(kernel.l2norm), offsets)
    parts = prep(qf, kf, vf, bf)
    sc = scan(heads, dim, dtype, has_initial, offsets)
    o, ht = sc(*parts, h0)
    return o.reshape(batch, seq_len, heads, v.shape[-1]), ht
