"""Dense MLA decode kernels for Ascend 950; shared KV is also the value."""

import functools

import tilelang
import tilelang.ascend.language as T
import torch
import torch.nn.functional as F
from tilelang.layout import make_ascend_compact_nz_layout

from tileops.backend import register_kernel_type
from tileops.kernels.attention.call_spec import MLADecodeCall, MLADecodeFwdInterface
from tileops.kernels.kernel_base import Kernel

__all__ = ["AscendMLADecodeKernel"]


@functools.lru_cache(maxsize=64)
def _partials(
    sq,
    h,
    g,
    dim,
    rope,
    dtype,
    scale,
    ns,
    ps,
    fp8,
    causal,
    fuse_output=False,
    wide_keys=False,
):
    dense = not ps
    b = T.dynamic("batch")
    nk = T.dynamic("keys_or_pool")
    width = T.dynamic("page_table_width")
    hg = h // g
    bm = 32 if hg <= 32 else 64
    bn = 128 if wide_keys else 64
    assert not wide_keys or (dense and not fp8)
    ht = (hg + bm - 1) // bm
    qp = (dim + 63) // 64 * 64
    rp = (rope + 63) // 64 * 64
    dq = qp + rp
    native_page = fp8 and ps % bn == 0 and dim == qp and rope == rp
    kt = "uint8" if fp8 else dtype
    shape = (b, nk, g, qp) if dense else (nk, dim + rope)
    partial_shape = (b, sq, h, dim) if fuse_output else (b, sq, g, ht, ns, bm, qp)
    assert not fuse_output or (dense and ns == 1 and hg % bm == 0 and dim == qp)

    def decode(raw):
        if not fp8:
            return raw
        u = T.cast(raw, "uint32")
        e = (u >> 3) & 15
        m = u & 7
        mag = T.if_then_else(
            e == 0,
            T.cast(m, "float32") * 0.001953125,
            T.reinterpret(((e + 120) << 23) | (m << 20), "float32"),
        )
        return T.if_then_else(
            (u & 127) == 127,
            T.reinterpret(T.uint32(0x7FC00000), "float32"),
            T.if_then_else((u & 128) != 0, -mag, mag),
        )

    @T.prim_func
    def main(
        q: T.Tensor((b, sq, g, ht * bm, dq), dtype),
        keys: T.Tensor(shape, kt),
        kpe: T.Tensor((b, nk, g, rp), dtype) if dense and rope else None,
        table: T.Tensor((b, width), "int32") if ps else None,
        lengths: T.Tensor((b,), "int32") if ps else None,
        kv_scale: T.Tensor((1,), "float32") if fp8 else None,
        live_dense: T.int32,
        numerator: T.Tensor(partial_shape, dtype if fuse_output else "float32"),
        stats: T.Tensor((b, sq, g, ht, ns, bm, 2), "float32") if not fuse_output else None,
    ):
        jobs = b * sq * g * ht * ns
        with T.MixedKernel(jobs) as (bx, sub):
            split = bx % ns
            tile = bx // ns % ht
            group = bx // (ns * ht) % g
            query = bx // (ns * ht * g) % sq
            batch = bx // (ns * ht * g * sq)
            length = live_dense if dense else lengths[batch]
            live = length - sq + query + 1 if ps and causal else length
            tiles = T.ceildiv(T.max(live, 0), bn)
            per = T.ceildiv(tiles, ns)
            ql = T.alloc_l1((bm, dq), dtype)
            kl = T.alloc_l1((bn, qp), dtype)
            if rope:
                rl = T.alloc_l1((bn, rp), dtype)
            prob = T.alloc_l1((bm, bn), dtype)
            la = T.alloc_l0a((bm, 64), dtype)
            lb = T.alloc_l0b((bn, 64), dtype)
            l0c = T.alloc_l0c((bm, bn), "float32")
            pa = T.alloc_l0a((bm, bn), dtype)
            vb = T.alloc_l0b((64, bn), dtype)
            pv = T.alloc_l0c((bm, 64), "float32")
            su = T.alloc_shared((bm // 2, bn), "float32")
            pu = T.alloc_shared((bm // 2, bn), dtype)
            acc = T.alloc_shared((bm // 2, qp), "float32")
            part = T.alloc_shared((bm // 2, 64), "float32")
            mx = T.alloc_shared((bm // 2,), "float32")
            den = T.alloc_shared((bm // 2,), "float32")
            alpha = T.alloc_shared((bm // 2,), "float32")
            T.annotate_buffer_versions({la: 2, lb: 2, vb: 2, pv: 2, part: 2})
            if ps:
                ku = T.alloc_shared((bn // 2, qp), dtype)
                if rope:
                    ru = T.alloc_shared((bn // 2, rp), dtype)
            if native_page:
                raw_rows = T.alloc_shared((bn // 2, dq), "uint8")
                codes = T.view(raw_rows, (bn // 2, dq), dtype="float8_e4m3fn")
                words = T.view(raw_rows, (bn // 2, dq // 4), dtype="uint32")
            if fp8:
                cache_factor = T.alloc_shared((8,), "float32")
                T.copy(kv_scale[:1], cache_factor[:1])
            T.copy(q[batch, query, group, tile * bm : (tile + 1) * bm, :], ql)
            with T.SimtVF(threads=128):
                for rr, d in T.Parallel(bm // 2, qp):
                    acc[rr, d] = 0
                for rr in T.Parallel(bm // 2):
                    mx[rr] = -3.402823466e38
                    den[rr] = 0
            for it in T.serial(split * per, T.min((split + 1) * per, tiles)):
                start = it * bn
                if dense:
                    T.copy(keys[batch, start : start + bn, group, :], kl)
                    if rope:
                        T.copy(kpe[batch, start : start + bn, group, :], rl)
                elif native_page:
                    # One contiguous page segment per vector lane group. Clear only
                    # a partial segment so padded NaNs cannot enter the value product.
                    first = start + sub * (bn // 2)
                    used = T.min(bn // 2, T.max(0, live - first))
                    if used < bn // 2:
                        T.fill(words, T.uint32(0))
                    if used > 0:
                        base = table[batch, start // ps] * ps + first % ps
                        T.copy(keys[base : base + used, :], raw_rows[:used, :])
                    with T.SimdVF():
                        mask = T.simd.pset(32)
                        for rr in T.serial(bn // 2):
                            for col in T.serial(qp // 64):
                                payload = T.simd.vld(codes[rr, col * 64], dist="UNPK4_B8")
                                value = T.simd.vcvt(
                                    T.simd.vcvt(payload, "float32"),
                                    dtype,
                                    round="ROUND_R",
                                    sat=False,
                                    part=0,
                                )
                                T.simd.vsts(ku[rr, col * 64], value, mask, dist="PK_B32")
                            if rope:
                                for col in T.serial(rp // 64):
                                    payload = T.simd.vld(codes[rr, qp + col * 64], dist="UNPK4_B8")
                                    value = T.simd.vcvt(
                                        T.simd.vcvt(payload, "float32"),
                                        dtype,
                                        round="ROUND_R",
                                        sat=False,
                                        part=0,
                                    )
                                    T.simd.vsts(ru[rr, col * 64], value, mask, dist="PK_B32")
                    T.dual_copy(ku, kl)
                    if rope:
                        T.dual_copy(ru, rl)
                else:
                    if not fp8 and ps % bn == 0 and dim == qp and rope == rp and start + bn <= live:
                        base = table[batch, start // ps] * ps + start % ps
                        T.copy(keys[base : base + bn, :dim], kl)
                        if rope:
                            T.copy(keys[base : base + bn, dim : dim + rope], rl)
                    else:
                        with T.SimtVF(threads=256):
                            for rr, d in T.Parallel(bn // 2, qp):
                                idx = start + sub * (bn // 2) + rr
                                if idx < live and d < dim:
                                    base = table[batch, idx // ps] * ps + idx % ps
                                    ku[rr, d] = T.cast(decode(keys[base, d]), dtype)
                                else:
                                    ku[rr, d] = 0
                            if rope:
                                for rr, d in T.Parallel(bn // 2, rp):
                                    idx = start + sub * (bn // 2) + rr
                                    if idx < live and d < rope:
                                        base = table[batch, idx // ps] * ps + idx % ps
                                        ru[rr, d] = T.cast(decode(keys[base, dim + d]), dtype)
                                    else:
                                        ru[rr, d] = 0
                        T.dual_copy(ku, kl)
                        if rope:
                            T.dual_copy(ru, rl)
                for j in T.Pipelined(qp // 64, num_stages=2):
                    c = j * 64
                    T.copy(ql[:, c : c + 64], la)
                    T.copy(kl[:, c : c + 64], lb)
                    T.gemm(la, lb, l0c, transpose_B=True, clear_accum=j == 0)
                if rope:
                    for j in T.serial(rp // 64):
                        c = j * 64
                        T.copy(ql[:, qp + c : qp + c + 64], la)
                        T.copy(rl[:, c : c + 64], lb)
                        T.gemm(la, lb, l0c, transpose_B=True, clear_accum=False)
                T.dual_copy(l0c, su)
                with T.SimdVF():
                    mask = T.simd.pset(32)
                    one = T.simd.pset(32, "PAT_VL1")
                    if not wide_keys:
                        visible = T.simd.update_mask(T.min(bn, T.max(0, live - start)), 32)
                        negative = T.simd.vdup(-T.infinity("float32"), "float32", mask)
                    for rr in T.serial(bm // 2):
                        z = T.simd.vmuls(T.simd.vld(su[rr, 0]), T.float32(scale), mask)
                        if fp8:
                            z = T.simd.vmul(z, T.simd.vld(cache_factor[0], dist="BRC_B32"), mask)
                        if wide_keys:
                            upper = T.simd.vmuls(T.simd.vld(su[rr, 64]), T.float32(scale), mask)
                            largest = T.simd.vmax(z, upper, mask)
                        else:
                            z = T.simd.vsel(z, negative, visible)
                            largest = z
                        old = T.simd.vld(mx[rr], dist="BRC_B32")
                        peak = T.simd.vmax(
                            old, T.simd.vdupv(T.simd.vcmax(largest, mask), mask), mask
                        )
                        adj = T.simd.vexpdif(old, peak, mask)
                        p = T.simd.vexpdif(z, peak, mask)
                        if wide_keys:
                            p1 = T.simd.vexpdif(upper, peak, mask)
                            summands = T.simd.vadd(p, p1, mask)
                            T.simd.vsts(
                                pu[rr, 64],
                                T.simd.vcvt(p1, dtype, round="ROUND_R", sat=False, part=0),
                                mask,
                                dist="PK_B32",
                            )
                        else:
                            summands = p
                        dsum = T.simd.vadd(
                            T.simd.vmul(T.simd.vld(den[rr], dist="BRC_B32"), adj, mask),
                            T.simd.vcadd(summands, mask),
                            one,
                        )
                        T.simd.vsts(mx[rr], peak, one, dist="ONEPT_B32")
                        T.simd.vsts(den[rr], dsum, one, dist="ONEPT_B32")
                        T.simd.vsts(alpha[rr], adj, one, dist="ONEPT_B32")
                        T.simd.vsts(
                            pu[rr, 0],
                            T.simd.vcvt(p, dtype, round="ROUND_R", sat=False, part=0),
                            mask,
                            dist="PK_B32",
                        )
                T.dual_copy(pu, prob)
                T.copy(prob, pa)
                for j in T.Pipelined(qp // 64, num_stages=2):
                    c = j * 64
                    T.copy(kl[:, c : c + 64], vb, transpose=True)
                    T.gemm(pa, vb, pv, transpose_B=True, clear_accum=True)
                    T.dual_copy(pv, part)
                    with T.SimdVF():
                        mask = T.simd.pset(32)
                        for rr in T.serial(bm // 2):
                            prior = T.simd.vmul(
                                T.simd.vld(acc[rr, c]),
                                T.simd.vld(alpha[rr], dist="BRC_B32"),
                                mask,
                            )
                            T.simd.vsts(
                                acc[rr, c],
                                T.simd.vadd(prior, T.simd.vld(part[rr, 0]), mask),
                                mask,
                            )
            if fuse_output:
                result = T.alloc_shared((bm // 2, qp), dtype)
                with T.SimdVF():
                    mask = T.simd.pset(32)
                    for rr in T.serial(bm // 2):
                        divisor = T.simd.vld(den[rr], dist="BRC_B32")
                        for col in T.serial(qp // 64):
                            v = T.simd.vdiv(T.simd.vld(acc[rr, col * 64]), divisor, mask)
                            T.simd.vsts(
                                result[rr, col * 64],
                                T.simd.vcvt(v, dtype, round="ROUND_R", sat=False, part=0),
                                mask,
                                dist="PK_B32",
                            )
                first_head = group * hg + tile * bm + sub * (bm // 2)
                T.copy(result, numerator[batch, query, first_head : first_head + bm // 2, :])
            else:
                T.copy(
                    acc,
                    numerator[
                        batch,
                        query,
                        group,
                        tile,
                        split,
                        sub * (bm // 2) : (sub + 1) * (bm // 2),
                        :,
                    ],
                )
                with T.SimtVF(threads=64):
                    for rr in T.Parallel(bm // 2):
                        stats[batch, query, group, tile, split, sub * (bm // 2) + rr, 0] = mx[rr]
                        stats[batch, query, group, tile, split, sub * (bm // 2) + rr, 1] = den[rr]

    return tilelang.compile(main, target="ascend", out_idx=-1 if fuse_output else [-2, -1])


@functools.lru_cache(maxsize=64)
def _dense_partials(
    sq,
    h,
    g,
    dim,
    rope,
    dtype,
    scale,
    ns,
    ps,
    fp8,
    causal,
    fuse_output=False,
    wide_keys=False,
    cube_cores=28,
):
    b = T.dynamic("batch")
    nk = T.dynamic("keys_or_pool")
    hg = h // g
    assert True
    ht = (hg + 64 - 1) // 64
    kt = dtype
    shape = (b, nk, g, 512)
    partial_shape = (b, 1, h, 512) if fuse_output else (b, 1, g, ht, ns, 64, 512)
    assert not fuse_output or (True and ns == 1 and (hg % 64 == 0) and True)

    @T.prim_func
    def main(
        q: T.Tensor((b, 1, g, ht * 64, 512), dtype),
        q_pe: T.Tensor((b, 1, g, ht * 64, 64), dtype),
        keys: T.Tensor(shape, kt),
        kpe: T.Tensor((b, nk, g, 64), dtype),
        table: None,
        lengths: None,
        kv_scale: None,
        live_dense: T.int32,
        numerator: T.Tensor(partial_shape, dtype if fuse_output else "float32"),
        stats: T.Tensor((b, 1, g, ht, ns, 64, 2), "float32") if not fuse_output else None,
    ):
        jobs = b * 1 * g * ht * ns
        with T.MixedKernel(cube_cores) as (core, sub):
            for bx in T.serial(core, jobs, cube_cores):
                T.set_mmad_direction("n")
                split = bx % ns
                tile = bx // ns % ht
                group = bx // (ns * ht) % g
                query = bx // (ns * ht * g) % 1
                batch = bx // (ns * ht * g * 1)
                tiles = nk // 128
                per = T.ceildiv(tiles, ns)
                ql = T.alloc_l1((64, 576), dtype)
                kl = T.alloc_l1((128, 512), dtype)
                rl = T.alloc_l1((128, 64), dtype)
                prob = T.alloc_l1((64, 128), dtype)
                la = T.alloc_l0a((64, 128), dtype)
                lb = T.alloc_l0b((128, 128), dtype)
                l0c = T.alloc_l0c((64, 128), "float32")
                pa = T.alloc_l0a((64, 128), dtype)
                pv = T.alloc_l0c((64, 128), "float32")
                su = T.alloc_shared((32, 128), "float32")
                pu = T.alloc_shared((33, 128), dtype)
                T.annotate_layout({pu: make_ascend_compact_nz_layout(pu)})
                acc = T.alloc_shared((32, 512), "float32")
                part = T.alloc_shared((32, 128), "float32")
                mx = T.alloc_shared((32,), "float32")
                den = T.alloc_shared((32,), "float32")
                alpha = T.alloc_shared((32,), "float32")
                T.annotate_buffer_versions({la: 2, lb: 2, pv: 2, part: 2})
                T.annotate_buffer_versions({kl: 3, rl: 2, prob: 1, l0c: 2, su: 2, pu: 2, alpha: 2})
                T.copy(q[batch, query, group, tile * 64 : (tile + 1) * 64, :], ql[:, :512])
                T.copy(q_pe[batch, query, group, tile * 64 : (tile + 1) * 64, :], ql[:, 512:576])
                with T.SimtVF(threads=128):
                    for rr, d in T.Parallel(32, 512):
                        acc[rr, d] = 0
                    for rr in T.Parallel(32):
                        mx[rr] = -3.402823466e38
                        den[rr] = 0
                for it in T.Pipelined(
                    split * per,
                    T.min((split + 1) * per, tiles),
                    num_stages=3,
                    annotations={"enable_offset": True},
                ):
                    with T.Stage(0):
                        start = it * 128
                        T.copy(keys[batch, start : start + 128, group, :], kl)
                        T.copy(kpe[batch, start : start + 128, group, :], rl)
                    with T.Stage(1):
                        for j in T.Pipelined(4, num_stages=2):
                            c = j * 128
                            T.copy(ql[:, c : c + 128], la)
                            T.copy(kl[:, c : c + 128], lb[:, :128])
                            T.gemm(
                                la,
                                lb[:, :128],
                                l0c,
                                transpose_B=True,
                                clear_accum=j == 0,
                                unit_flag_ctrl=2,
                            )
                        for j in T.serial(1):
                            c = j * 64
                            T.copy(ql[:, 512 + c : 512 + c + 64], la[:, :64])
                            T.copy(rl[:, c : c + 64], lb[:, :64])
                            T.gemm(
                                la[:, :64],
                                lb[:, :64],
                                l0c,
                                transpose_B=True,
                                clear_accum=False,
                                unit_flag_ctrl=3,
                            )
                        T.dual_copy(l0c, su, unit_flag_ctrl=3)
                        with T.SimdVF():
                            mask = T.simd.pset(32)
                            one = T.simd.pset(32, "PAT_VL1")
                            b16 = T.simd.pset(16, "PAT_VL128")
                            dst_nz = T.simd.make_ubuf_ptr(
                                T.access_ptr(pu[0, 0], "w", 33, 128), dtype
                            )
                            for rr in T.serial(32):
                                even, odd = T.simd.vld2(su[rr, 0], dist="DINTLV_B32")
                                z = T.simd.vmuls(even, T.float32(scale), mask)
                                upper = T.simd.vmuls(odd, T.float32(scale), mask)
                                largest = T.simd.vmax(z, upper, mask)
                                old = T.simd.vld(mx[rr], dist="BRC_B32")
                                peak = T.simd.vmax(
                                    old, T.simd.vdupv(T.simd.vcmax(largest, mask), mask), mask
                                )
                                adj = T.simd.vexpdif(old, peak, mask)
                                p = T.simd.vexpdif(z, peak, mask)
                                p1 = T.simd.vexpdif(upper, peak, mask)
                                summands = T.simd.vadd(p, p1, mask)
                                ep = T.simd.vcvt(p, dtype, mask, round="ROUND_R", sat=False, part=0)
                                op = T.simd.vcvt(
                                    p1, dtype, mask, round="ROUND_R", sat=False, part=1
                                )
                                packed = T.simd.vor(
                                    T.reinterpret(ep, "uint16x128"),
                                    T.reinterpret(op, "uint16x128"),
                                    b16,
                                )
                                dst_nz = T.simd.vsstb(
                                    T.reinterpret(packed, dtype + "x128"),
                                    dst_nz,
                                    T.int32(2162689),
                                    b16,
                                    update=True,
                                )
                                dsum = T.simd.vadd(
                                    T.simd.vmul(T.simd.vld(den[rr], dist="BRC_B32"), adj, mask),
                                    T.simd.vcadd(summands, mask),
                                    one,
                                )
                                T.simd.vsts(mx[rr], peak, one, dist="ONEPT_B32")
                                T.simd.vsts(den[rr], dsum, one, dist="ONEPT_B32")
                                T.simd.vsts(alpha[rr], adj, one, dist="ONEPT_B32")
                        T.dual_copy(pu[:32, :], prob)
                    with T.Stage(2):
                        T.copy(prob, pa)
                        for j in T.Pipelined(4, num_stages=2):
                            c = j * 128
                            T.copy(kl[:, c : c + 128], lb, transpose=True)
                            T.gemm(pa, lb, pv, transpose_B=True, clear_accum=True, unit_flag_ctrl=3)
                            T.dual_copy(pv, part, unit_flag_ctrl=3)
                            with T.SimdVF():
                                mask = T.simd.pset(32)
                                v0 = T.simd.alloc_local((1,), "float32")
                                v1 = T.simd.alloc_local((1,), "float32")
                                for rr in T.serial(32):
                                    al = T.simd.vld(alpha[rr], dist="BRC_B32")
                                    v0[0] = T.simd.vld(acc[rr, c])
                                    T.simd.vmadd(v0[0], al, T.simd.vld(part[rr, 0]), mask)
                                    T.simd.vsts(acc[rr, c], v0[0], mask)
                                    v1[0] = T.simd.vld(acc[rr, c + 64])
                                    T.simd.vmadd(v1[0], al, T.simd.vld(part[rr, 64]), mask)
                                    T.simd.vsts(acc[rr, c + 64], v1[0], mask)
                if fuse_output:
                    result = T.alloc_shared((32, 512), dtype)
                    with T.SimdVF():
                        mask = T.simd.pset(32)
                        for rr in T.serial(32):
                            divisor = T.simd.vld(den[rr], dist="BRC_B32")
                            reciprocal = T.simd.vdiv(
                                T.simd.vdup(T.float32(1), "float32", mask), divisor, mask
                            )
                            for col in T.serial(8):
                                v = T.simd.vmul(T.simd.vld(acc[rr, col * 64]), reciprocal, mask)
                                T.simd.vsts(
                                    result[rr, col * 64],
                                    T.simd.vcvt(v, dtype, round="ROUND_R", sat=False, part=0),
                                    mask,
                                    dist="PK_B32",
                                )
                    first_head = group * hg + tile * 64 + sub * 32
                    T.copy(result, numerator[batch, query, first_head : first_head + 32, :])
                else:
                    T.copy(
                        acc,
                        numerator[batch, query, group, tile, split, sub * 32 : (sub + 1) * 32, :],
                    )
                    with T.SimtVF(threads=64):
                        for rr in T.Parallel(32):
                            stats[batch, query, group, tile, split, sub * 32 + rr, 0] = mx[rr]
                            stats[batch, query, group, tile, split, sub * 32 + rr, 1] = den[rr]

    return tilelang.compile(main, target="ascend", out_idx=-1 if fuse_output else [-2, -1])


@functools.lru_cache(maxsize=48)
def _finish(sq, h, g, dim, dtype, ns, fp8, with_lse):
    b = T.dynamic("batch")
    hg = h // g
    bm = 32 if hg <= 32 else 64
    ht = (hg + bm - 1) // bm
    qp = (dim + 63) // 64 * 64

    @T.prim_func
    def main(
        numerator: T.Tensor((b, sq, g, ht, ns, bm, qp), "float32"),
        stats: T.Tensor((b, sq, g, ht, ns, bm, 2), "float32"),
        kv_scale: T.Tensor((1,), "float32") if fp8 else None,
        out: T.Tensor((b, sq, h, dim), dtype),
        lse: T.Tensor((b, h, sq), "float32") if with_lse else None,
    ):
        with T.Kernel(64) as bx:
            tilebuf = T.alloc_shared((ns, qp), "float32")
            weights = T.alloc_shared((ns,), "float32")
            result = T.alloc_shared((qp,), dtype)
            for task in T.serial(bx, b * sq * h, 64):
                batch = task // (sq * h)
                query = task // h % sq
                head = task % h
                group = head // hg
                tile = head % hg // bm
                rr = head % hg % bm
                for j in T.serial(ns):
                    T.copy(numerator[batch, query, group, tile, j, rr, :], tilebuf[j, :])
                with T.SimtVF(threads=32):
                    for _ in T.Parallel(1):
                        peak = T.alloc_local((1,), "float32")
                        den = T.alloc_local((1,), "float32")
                        peak[0] = -3.402823466e38
                        den[0] = 0
                        for j in T.serial(ns):
                            peak[0] = T.max(peak[0], stats[batch, query, group, tile, j, rr, 0])
                        for j in T.serial(ns):
                            w = T.exp(stats[batch, query, group, tile, j, rr, 0] - peak[0])
                            den[0] += w * stats[batch, query, group, tile, j, rr, 1]
                        for j in T.serial(ns):
                            w = T.exp(stats[batch, query, group, tile, j, rr, 0] - peak[0])
                            weight = T.if_then_else(den[0] > 0, w / den[0], 0)
                            weights[j] = weight * kv_scale[0] if fp8 else weight
                        if with_lse:
                            lse[batch, head, query] = T.if_then_else(
                                den[0] > 0,
                                peak[0] + T.log(den[0]),
                                -T.infinity("float32"),
                            )
                with T.SimdVF():
                    mask = T.simd.pset(32)
                    for col in T.serial(qp // 64):
                        acc = T.simd.alloc_local((1,), "float32")
                        acc[0] = T.simd.vdup(T.float32(0), "float32", mask)
                        for j in T.serial(ns):
                            v = T.simd.vld(tilebuf[j, col * 64])
                            w = T.simd.vld(weights[j], dist="BRC_B32")
                            acc[0] = T.simd.vadd(acc[0], T.simd.vmul(v, w, mask), mask)
                        T.simd.vsts(
                            result[col * 64],
                            T.simd.vcvt(acc[0], dtype, round="ROUND_R", sat=False, part=0),
                            mask,
                            dist="PK_B32",
                        )
                T.copy(result[:dim], out[batch, query, head, :])

    return tilelang.compile(main, target="ascend", out_idx=[-2, -1] if with_lse else -1)


def _qpack(q, rope, g):
    b, s, h, d = q.shape
    hg = h // g
    bm = 32 if hg <= 32 else 64
    if d % 64:
        q = F.pad(q, (0, (-d) % 64))
    if rope.shape[-1] % 64:
        rope = F.pad(rope, (0, (-rope.shape[-1]) % 64))
    merged = torch.cat((q, rope), -1).reshape(b, s, g, hg, -1)
    return F.pad(merged, (0, 0, 0, (-hg) % bm)) if hg % bm else merged


@functools.lru_cache(maxsize=64)
def _dense_partials_direct(
    sq, h, g, dim, rope, dtype, scale, ns, ps, fp8, causal, fuse_output=False, wide_keys=False
):
    b = T.dynamic("batch")
    nk = T.dynamic("keys_or_pool")
    hg = h // g
    assert True
    ht = (hg + 64 - 1) // 64
    kt = dtype
    shape = (b, nk, g, 512)
    partial_shape = (b, 1, h, 512) if fuse_output else (b, 1, g, ht, ns, 64, 512)
    assert not fuse_output or (True and ns == 1 and (hg % 64 == 0) and True)

    @T.prim_func
    def main(
        q: T.Tensor((b, 1, g, ht * 64, 512), dtype),
        q_pe: T.Tensor((b, 1, g, ht * 64, 64), dtype),
        keys: T.Tensor(shape, kt),
        kpe: T.Tensor((b, nk, g, 64), dtype),
        table: None,
        lengths: None,
        kv_scale: None,
        live_dense: T.int32,
        numerator: T.Tensor(partial_shape, dtype if fuse_output else "float32"),
        stats: T.Tensor((b, 1, g, ht, ns, 64, 2), "float32") if not fuse_output else None,
    ):
        jobs = b * 1 * g * ht * ns
        with T.MixedKernel(jobs) as (bx, sub):
            T.set_mmad_direction("n")
            split = bx % ns
            tile = bx // ns % ht
            group = bx // (ns * ht) % g
            query = bx // (ns * ht * g) % 1
            batch = bx // (ns * ht * g * 1)
            tiles = nk // 128
            per = T.ceildiv(tiles, ns)
            ql = T.alloc_l1((64, 576), dtype)
            kl = T.alloc_l1((128, 512), dtype)
            rl = T.alloc_l1((128, 64), dtype)
            prob = T.alloc_l1((64, 128), dtype)
            la = T.alloc_l0a((64, 128), dtype)
            lb = T.alloc_l0b((128, 128), dtype)
            l0c = T.alloc_l0c((64, 128), "float32")
            pa = T.alloc_l0a((64, 128), dtype)
            pv = T.alloc_l0c((64, 128), "float32")
            su = T.alloc_shared((32, 128), "float32")
            pu = T.alloc_shared((33, 128), dtype)
            T.annotate_layout({pu: make_ascend_compact_nz_layout(pu)})
            acc = T.alloc_shared((32, 512), "float32")
            part = T.alloc_shared((32, 128), "float32")
            mx = T.alloc_shared((32,), "float32")
            den = T.alloc_shared((32,), "float32")
            alpha = T.alloc_shared((32,), "float32")
            T.annotate_buffer_versions({la: 2, lb: 2, pv: 2, part: 2})
            T.annotate_buffer_versions({kl: 3, rl: 2, prob: 1, l0c: 2, su: 2, pu: 2, alpha: 2})
            T.copy(q[batch, query, group, tile * 64 : (tile + 1) * 64, :], ql[:, :512])
            T.copy(q_pe[batch, query, group, tile * 64 : (tile + 1) * 64, :], ql[:, 512:576])
            with T.SimtVF(threads=128):
                for rr, d in T.Parallel(32, 512):
                    acc[rr, d] = 0
                for rr in T.Parallel(32):
                    mx[rr] = -3.402823466e38
                    den[rr] = 0
            for it in T.Pipelined(
                split * per,
                T.min((split + 1) * per, tiles),
                num_stages=3,
                annotations={"enable_offset": True},
            ):
                with T.Stage(0):
                    start = it * 128
                    T.copy(keys[batch, start : start + 128, group, :], kl)
                    T.copy(kpe[batch, start : start + 128, group, :], rl)
                with T.Stage(1):
                    for j in T.Pipelined(4, num_stages=2):
                        c = j * 128
                        T.copy(ql[:, c : c + 128], la)
                        T.copy(kl[:, c : c + 128], lb[:, :128])
                        T.gemm(
                            la,
                            lb[:, :128],
                            l0c,
                            transpose_B=True,
                            clear_accum=j == 0,
                            unit_flag_ctrl=2,
                        )
                    for j in T.serial(1):
                        c = j * 64
                        T.copy(ql[:, 512 + c : 512 + c + 64], la[:, :64])
                        T.copy(rl[:, c : c + 64], lb[:, :64])
                        T.gemm(
                            la[:, :64],
                            lb[:, :64],
                            l0c,
                            transpose_B=True,
                            clear_accum=False,
                            unit_flag_ctrl=3,
                        )
                    T.dual_copy(l0c, su, unit_flag_ctrl=3)
                    with T.SimdVF():
                        mask = T.simd.pset(32)
                        one = T.simd.pset(32, "PAT_VL1")
                        b16 = T.simd.pset(16, "PAT_VL128")
                        dst_nz = T.simd.make_ubuf_ptr(T.access_ptr(pu[0, 0], "w", 33, 128), dtype)
                        for rr in T.serial(32):
                            even, odd = T.simd.vld2(su[rr, 0], dist="DINTLV_B32")
                            z = T.simd.vmuls(even, T.float32(scale), mask)
                            upper = T.simd.vmuls(odd, T.float32(scale), mask)
                            largest = T.simd.vmax(z, upper, mask)
                            old = T.simd.vld(mx[rr], dist="BRC_B32")
                            peak = T.simd.vmax(
                                old, T.simd.vdupv(T.simd.vcmax(largest, mask), mask), mask
                            )
                            adj = T.simd.vexpdif(old, peak, mask)
                            p = T.simd.vexpdif(z, peak, mask)
                            p1 = T.simd.vexpdif(upper, peak, mask)
                            summands = T.simd.vadd(p, p1, mask)
                            ep = T.simd.vcvt(p, dtype, mask, round="ROUND_R", sat=False, part=0)
                            op = T.simd.vcvt(p1, dtype, mask, round="ROUND_R", sat=False, part=1)
                            packed = T.simd.vor(
                                T.reinterpret(ep, "uint16x128"),
                                T.reinterpret(op, "uint16x128"),
                                b16,
                            )
                            dst_nz = T.simd.vsstb(
                                T.reinterpret(packed, dtype + "x128"),
                                dst_nz,
                                T.int32(2162689),
                                b16,
                                update=True,
                            )
                            dsum = T.simd.vadd(
                                T.simd.vmul(T.simd.vld(den[rr], dist="BRC_B32"), adj, mask),
                                T.simd.vcadd(summands, mask),
                                one,
                            )
                            T.simd.vsts(mx[rr], peak, one, dist="ONEPT_B32")
                            T.simd.vsts(den[rr], dsum, one, dist="ONEPT_B32")
                            T.simd.vsts(alpha[rr], adj, one, dist="ONEPT_B32")
                    T.dual_copy(pu[:32, :], prob)
                with T.Stage(2):
                    T.copy(prob, pa)
                    for j in T.Pipelined(4, num_stages=2):
                        c = j * 128
                        T.copy(kl[:, c : c + 128], lb, transpose=True)
                        T.gemm(pa, lb, pv, transpose_B=True, clear_accum=True, unit_flag_ctrl=3)
                        T.dual_copy(pv, part, unit_flag_ctrl=3)
                        with T.SimdVF():
                            mask = T.simd.pset(32)
                            v0 = T.simd.alloc_local((1,), "float32")
                            v1 = T.simd.alloc_local((1,), "float32")
                            for rr in T.serial(32):
                                al = T.simd.vld(alpha[rr], dist="BRC_B32")
                                v0[0] = T.simd.vld(acc[rr, c])
                                T.simd.vmadd(v0[0], al, T.simd.vld(part[rr, 0]), mask)
                                T.simd.vsts(acc[rr, c], v0[0], mask)
                                v1[0] = T.simd.vld(acc[rr, c + 64])
                                T.simd.vmadd(v1[0], al, T.simd.vld(part[rr, 64]), mask)
                                T.simd.vsts(acc[rr, c + 64], v1[0], mask)
            if fuse_output:
                result = T.alloc_shared((32, 512), dtype)
                with T.SimdVF():
                    mask = T.simd.pset(32)
                    for rr in T.serial(32):
                        divisor = T.simd.vld(den[rr], dist="BRC_B32")
                        reciprocal = T.simd.vdiv(
                            T.simd.vdup(T.float32(1), "float32", mask), divisor, mask
                        )
                        for col in T.serial(8):
                            v = T.simd.vmul(T.simd.vld(acc[rr, col * 64]), reciprocal, mask)
                            T.simd.vsts(
                                result[rr, col * 64],
                                T.simd.vcvt(v, dtype, round="ROUND_R", sat=False, part=0),
                                mask,
                                dist="PK_B32",
                            )
                first_head = group * hg + tile * 64 + sub * 32
                T.copy(result, numerator[batch, query, first_head : first_head + 32, :])
            else:
                T.copy(
                    acc, numerator[batch, query, group, tile, split, sub * 32 : (sub + 1) * 32, :]
                )
                with T.SimtVF(threads=64):
                    for rr in T.Parallel(32):
                        stats[batch, query, group, tile, split, sub * 32 + rr, 0] = mx[rr]
                        stats[batch, query, group, tile, split, sub * 32 + rr, 1] = den[rr]

    return tilelang.compile(main, target="ascend", out_idx=-1 if fuse_output else [-2, -1])


@functools.lru_cache(maxsize=48)
def _dense_partials_direct_inline(h, g, dim, rope, dtype, scale, ns):
    """Split-K partials plus an in-kernel cross-core merge for small batches.

    Mirrors _dense_partials_direct, then runs a device-wide AIV barrier and
    reduces the FP32 partials in the same kernel so no second finish launch
    is needed.  The dispatch keeps grid <= cube_cores so the FFTS+ AIV
    SyncAll cannot deadlock across waves.
    """
    assert dim == 512 and rope == 64
    sync_src = r"""
__aicore__ inline void mla_aiv_sync_all(int sid, __gm__ void* nptr, __gm__ void* sptr) {
  (void)sid; (void)nptr; (void)sptr;
  if ASCEND_IS_AIV {
    pipe_barrier(pipe_t::PIPE_ALL);
    asc_sync_inter_arrive(pipe_t::PIPE_MTE3, 14);
    asc_sync_inter_wait(pipe_t::PIPE_S, 14);
  }
}
"""
    b = T.dynamic("batch")
    nk = T.dynamic("keys_or_pool")
    hg = h // g
    ht = (hg + 64 - 1) // 64
    shape = (b, nk, g, 512)

    @T.prim_func
    def main(
        q: T.Tensor((b, 1, g, ht * 64, 512), dtype),
        q_pe: T.Tensor((b, 1, g, ht * 64, 64), dtype),
        keys: T.Tensor(shape, dtype),
        kpe: T.Tensor((b, nk, g, 64), dtype),
        live_dense: T.int32,
        numerator: T.Tensor((b, 1, g, ht, ns, 64, 512), "float32"),
        stats: T.Tensor((b, 1, g, ht, ns, 64, 2), "float32"),
        out: T.Tensor((b, 1, h, 512), dtype),
    ):
        jobs = b * 1 * g * ht * ns
        with T.MixedKernel(jobs) as (bx, sub):
            T.import_source(sync_src)
            T.set_mmad_direction("n")
            split = bx % ns
            tile = bx // ns % ht
            group = bx // (ns * ht) % g
            batch = bx // (ns * ht * g)
            tiles = nk // 128
            per = T.ceildiv(tiles, ns)
            ql = T.alloc_l1((64, 576), dtype)
            kl = T.alloc_l1((128, 512), dtype)
            rl = T.alloc_l1((128, 64), dtype)
            prob = T.alloc_l1((64, 128), dtype)
            la = T.alloc_l0a((64, 128), dtype)
            lb = T.alloc_l0b((128, 128), dtype)
            l0c = T.alloc_l0c((64, 128), "float32")
            pa = T.alloc_l0a((64, 128), dtype)
            pv = T.alloc_l0c((64, 128), "float32")
            su = T.alloc_shared((32, 128), "float32")
            pu = T.alloc_shared((33, 128), dtype)
            T.annotate_layout({pu: make_ascend_compact_nz_layout(pu)})
            acc = T.alloc_shared((32, 512), "float32")
            part = T.alloc_shared((32, 128), "float32")
            mx = T.alloc_shared((32,), "float32")
            den = T.alloc_shared((32,), "float32")
            alpha = T.alloc_shared((32,), "float32")
            tilebuf = T.alloc_shared((ns, 512), "float32")
            weights = T.alloc_shared((64,), "float32")
            maxima = T.alloc_shared((64,), "float32")
            denominators = T.alloc_shared((64,), "float32")
            result = T.alloc_shared((512,), dtype)
            T.annotate_buffer_versions({la: 2, lb: 2, pv: 2, part: 2})
            T.annotate_buffer_versions(
                {kl: 3, rl: 2, prob: 1, l0c: 2, su: 2, pu: 2, alpha: 2}
            )
            T.copy(q[batch, 0, group, tile * 64 : (tile + 1) * 64, :], ql[:, :512])
            T.copy(q_pe[batch, 0, group, tile * 64 : (tile + 1) * 64, :], ql[:, 512:576])
            with T.SimtVF(threads=128):
                for rr, d in T.Parallel(32, 512):
                    acc[rr, d] = 0
                for rr in T.Parallel(32):
                    mx[rr] = -3.402823466e38
                    den[rr] = 0
            for it in T.Pipelined(
                split * per,
                T.min((split + 1) * per, tiles),
                num_stages=3,
                annotations={"enable_offset": True},
            ):
                with T.Stage(0):
                    start = it * 128
                    T.copy(keys[batch, start : start + 128, group, :], kl)
                    T.copy(kpe[batch, start : start + 128, group, :], rl)
                with T.Stage(1):
                    for j in T.Pipelined(4, num_stages=2):
                        c = j * 128
                        T.copy(ql[:, c : c + 128], la)
                        T.copy(kl[:, c : c + 128], lb[:, :128])
                        T.gemm(
                            la,
                            lb[:, :128],
                            l0c,
                            transpose_B=True,
                            clear_accum=j == 0,
                            unit_flag_ctrl=2,
                        )
                    for j in T.serial(1):
                        c = j * 64
                        T.copy(ql[:, 512 + c : 512 + c + 64], la[:, :64])
                        T.copy(rl[:, c : c + 64], lb[:, :64])
                        T.gemm(
                            la[:, :64],
                            lb[:, :64],
                            l0c,
                            transpose_B=True,
                            clear_accum=False,
                            unit_flag_ctrl=3,
                        )
                    T.dual_copy(l0c, su, unit_flag_ctrl=3)
                    with T.SimdVF():
                        mask = T.simd.pset(32)
                        one = T.simd.pset(32, "PAT_VL1")
                        b16 = T.simd.pset(16, "PAT_VL128")
                        dst_nz = T.simd.make_ubuf_ptr(
                            T.access_ptr(pu[0, 0], "w", 33, 128), dtype
                        )
                        for rr in T.serial(32):
                            even, odd = T.simd.vld2(su[rr, 0], dist="DINTLV_B32")
                            z = T.simd.vmuls(even, T.float32(scale), mask)
                            upper = T.simd.vmuls(odd, T.float32(scale), mask)
                            largest = T.simd.vmax(z, upper, mask)
                            old = T.simd.vld(mx[rr], dist="BRC_B32")
                            peak = T.simd.vmax(
                                old, T.simd.vdupv(T.simd.vcmax(largest, mask), mask), mask
                            )
                            adj = T.simd.vexpdif(old, peak, mask)
                            p = T.simd.vexpdif(z, peak, mask)
                            p1 = T.simd.vexpdif(upper, peak, mask)
                            summands = T.simd.vadd(p, p1, mask)
                            ep = T.simd.vcvt(p, dtype, mask, round="ROUND_R", sat=False, part=0)
                            op = T.simd.vcvt(p1, dtype, mask, round="ROUND_R", sat=False, part=1)
                            packed = T.simd.vor(
                                T.reinterpret(ep, "uint16x128"),
                                T.reinterpret(op, "uint16x128"),
                                b16,
                            )
                            dst_nz = T.simd.vsstb(
                                T.reinterpret(packed, dtype + "x128"),
                                dst_nz,
                                T.int32(2162689),
                                b16,
                                update=True,
                            )
                            dsum = T.simd.vadd(
                                T.simd.vmul(T.simd.vld(den[rr], dist="BRC_B32"), adj, mask),
                                T.simd.vcadd(summands, mask),
                                one,
                            )
                            T.simd.vsts(mx[rr], peak, one, dist="ONEPT_B32")
                            T.simd.vsts(den[rr], dsum, one, dist="ONEPT_B32")
                            T.simd.vsts(alpha[rr], adj, one, dist="ONEPT_B32")
                    T.dual_copy(pu[:32, :], prob)
                with T.Stage(2):
                    T.copy(prob, pa)
                    for j in T.Pipelined(4, num_stages=2):
                        c = j * 128
                        T.copy(kl[:, c : c + 128], lb, transpose=True)
                        T.gemm(pa, lb, pv, transpose_B=True, clear_accum=True, unit_flag_ctrl=3)
                        T.dual_copy(pv, part, unit_flag_ctrl=3)
                        with T.SimdVF():
                            mask = T.simd.pset(32)
                            v0 = T.simd.alloc_local((1,), "float32")
                            v1 = T.simd.alloc_local((1,), "float32")
                            for rr in T.serial(32):
                                al = T.simd.vld(alpha[rr], dist="BRC_B32")
                                v0[0] = T.simd.vld(acc[rr, c])
                                T.simd.vmadd(v0[0], al, T.simd.vld(part[rr, 0]), mask)
                                T.simd.vsts(acc[rr, c], v0[0], mask)
                                v1[0] = T.simd.vld(acc[rr, c + 64])
                                T.simd.vmadd(v1[0], al, T.simd.vld(part[rr, 64]), mask)
                                T.simd.vsts(acc[rr, c + 64], v1[0], mask)
            T.copy(
                acc,
                numerator[batch, 0, group, tile, split, sub * 32 : (sub + 1) * 32, :],
            )
            with T.SimtVF(threads=64):
                for rr in T.Parallel(32):
                    stats[batch, 0, group, tile, split, sub * 32 + rr, 0] = mx[rr]
                    stats[batch, 0, group, tile, split, sub * 32 + rr, 1] = den[rr]

            # Device-wide AIV barrier: all partials are now visible in GM.
            # sub and the two buffer pointers are dummy dependencies: they bind the
            # call to the AIV stream, order it after this core's partial writes, and
            # order the merge loads after it. The helper ignores them.
            T.call_extern(
                "void",
                "mla_aiv_sync_all",
                sub,
                T.access_ptr(numerator[0, 0, 0, 0, 0, 0, 0], "rw", 1),
                T.access_ptr(stats[0, 0, 0, 0, 0, 0, 0], "rw", 1),
            )

            aid = bx * 2 + sub
            nav = jobs * 2
            ntasks = T.ceildiv(b * h, nav)
            for ti in T.serial(ntasks):
                hi = aid + ti * nav
                if hi < b * h:
                    hb = hi // h
                    hh = hi % h
                    hg_grp = hh // hg
                    hd_til = hh % hg // 64
                    hd_rr = hh % 64
                    for j in T.serial(ns):
                        T.copy(
                            numerator[hb, 0, hg_grp, hd_til, j, hd_rr, :],
                            tilebuf[j, :],
                        )
                    with T.SimtVF(threads=64):
                        for j in T.Parallel(64):
                            if j < ns:
                                maxima[j] = stats[hb, 0, hg_grp, hd_til, j, hd_rr, 0]
                                denominators[j] = stats[hb, 0, hg_grp, hd_til, j, hd_rr, 1]
                            else:
                                maxima[j] = -3.402823466e38
                                denominators[j] = 0
                    with T.SimdVF():
                        mask = T.simd.update_mask(ns, 32)
                        values = T.simd.vld(maxima[0])
                        peak = T.simd.vdupv(T.simd.vcmax(values, mask), mask)
                        unnormalized = T.simd.vexpdif(values, peak, mask)
                        weighted = T.simd.vmul(
                            unnormalized, T.simd.vld(denominators[0]), mask
                        )
                        total = T.simd.vdupv(T.simd.vcadd(weighted, mask), mask)
                        normalized = T.simd.vdiv(unnormalized, total, mask)
                        T.simd.vsts(weights[0], normalized, mask)
                    with T.SimdVF():
                        mask = T.simd.pset(32)
                        a0 = T.simd.alloc_local((1,), "float32")
                        a1 = T.simd.alloc_local((1,), "float32")
                        a2 = T.simd.alloc_local((1,), "float32")
                        a3 = T.simd.alloc_local((1,), "float32")
                        a4 = T.simd.alloc_local((1,), "float32")
                        a5 = T.simd.alloc_local((1,), "float32")
                        a6 = T.simd.alloc_local((1,), "float32")
                        a7 = T.simd.alloc_local((1,), "float32")
                        a0[0] = T.simd.vdup(T.float32(0), "float32", mask)
                        a1[0] = T.simd.vdup(T.float32(0), "float32", mask)
                        a2[0] = T.simd.vdup(T.float32(0), "float32", mask)
                        a3[0] = T.simd.vdup(T.float32(0), "float32", mask)
                        a4[0] = T.simd.vdup(T.float32(0), "float32", mask)
                        a5[0] = T.simd.vdup(T.float32(0), "float32", mask)
                        a6[0] = T.simd.vdup(T.float32(0), "float32", mask)
                        a7[0] = T.simd.vdup(T.float32(0), "float32", mask)
                        for j in T.serial(ns):
                            w = T.simd.vld(weights[j], dist="BRC_B32")
                            T.simd.vmula(a0[0], T.simd.vld(tilebuf[j, 0]), w, mask)
                            T.simd.vmula(a1[0], T.simd.vld(tilebuf[j, 64]), w, mask)
                            T.simd.vmula(a2[0], T.simd.vld(tilebuf[j, 128]), w, mask)
                            T.simd.vmula(a3[0], T.simd.vld(tilebuf[j, 192]), w, mask)
                            T.simd.vmula(a4[0], T.simd.vld(tilebuf[j, 256]), w, mask)
                            T.simd.vmula(a5[0], T.simd.vld(tilebuf[j, 320]), w, mask)
                            T.simd.vmula(a6[0], T.simd.vld(tilebuf[j, 384]), w, mask)
                            T.simd.vmula(a7[0], T.simd.vld(tilebuf[j, 448]), w, mask)
                        T.simd.vsts(
                            result[0],
                            T.simd.vcvt(a0[0], dtype, round="ROUND_R", sat=False, part=0),
                            mask,
                            dist="PK_B32",
                        )
                        T.simd.vsts(
                            result[64],
                            T.simd.vcvt(a1[0], dtype, round="ROUND_R", sat=False, part=0),
                            mask,
                            dist="PK_B32",
                        )
                        T.simd.vsts(
                            result[128],
                            T.simd.vcvt(a2[0], dtype, round="ROUND_R", sat=False, part=0),
                            mask,
                            dist="PK_B32",
                        )
                        T.simd.vsts(
                            result[192],
                            T.simd.vcvt(a3[0], dtype, round="ROUND_R", sat=False, part=0),
                            mask,
                            dist="PK_B32",
                        )
                        T.simd.vsts(
                            result[256],
                            T.simd.vcvt(a4[0], dtype, round="ROUND_R", sat=False, part=0),
                            mask,
                            dist="PK_B32",
                        )
                        T.simd.vsts(
                            result[320],
                            T.simd.vcvt(a5[0], dtype, round="ROUND_R", sat=False, part=0),
                            mask,
                            dist="PK_B32",
                        )
                        T.simd.vsts(
                            result[384],
                            T.simd.vcvt(a6[0], dtype, round="ROUND_R", sat=False, part=0),
                            mask,
                            dist="PK_B32",
                        )
                        T.simd.vsts(
                            result[448],
                            T.simd.vcvt(a7[0], dtype, round="ROUND_R", sat=False, part=0),
                            mask,
                            dist="PK_B32",
                        )
                    T.copy(result[:512], out[hb, 0, hh, :])

    return tilelang.compile(main, target="ascend")


@functools.lru_cache(maxsize=48)
def _dense_finish_heads(sq, h, g, dim, dtype, ns, fp8, with_lse, vector_cores=56):
    b = T.dynamic("batch")
    hg = h // g
    bm = 32 if hg <= 32 else 64
    ht = (hg + bm - 1) // bm
    qp = (dim + 63) // 64 * 64

    @T.prim_func
    def main(
        numerator: T.Tensor((b, sq, g, ht, ns, bm, qp), "float32"),
        stats: T.Tensor((b, sq, g, ht, ns, bm, 2), "float32"),
        kv_scale: T.Tensor((1,), "float32") if fp8 else None,
        out: T.Tensor((b, sq, h, dim), dtype),
        lse: T.Tensor((b, h, sq), "float32") if with_lse else None,
    ):
        with T.Kernel(vector_cores) as bx:
            tilebuf = T.alloc_shared((ns, qp), "float32")
            weights = T.alloc_shared((64,), "float32")
            maxima = T.alloc_shared((64,), "float32")
            denominators = T.alloc_shared((64,), "float32")
            result = T.alloc_shared((qp,), dtype)
            for task in T.serial(bx, b * sq * h, vector_cores):
                batch = task // (sq * h)
                query = task // h % sq
                head = task % h
                group = head // hg
                tile = head % hg // bm
                rr = head % hg % bm
                for j in T.serial(ns):
                    T.copy(numerator[batch, query, group, tile, j, rr, :], tilebuf[j, :])
                with T.SimtVF(threads=64):
                    for j in T.Parallel(64):
                        if j < ns:
                            maxima[j] = stats[batch, query, group, tile, j, rr, 0]
                            denominators[j] = stats[batch, query, group, tile, j, rr, 1]
                        else:
                            maxima[j] = -T.infinity("float32")
                            denominators[j] = 0
                with T.SimdVF():
                    mask = T.simd.update_mask(ns, 32)
                    values = T.simd.vld(maxima[0])
                    peak = T.simd.vdupv(T.simd.vcmax(values, mask), mask)
                    unnormalized = T.simd.vexpdif(values, peak, mask)
                    weighted = T.simd.vmul(unnormalized, T.simd.vld(denominators[0]), mask)
                    total = T.simd.vdupv(T.simd.vcadd(weighted, mask), mask)
                    normalized = T.simd.vdiv(unnormalized, total, mask)
                    T.simd.vsts(weights[0], normalized, mask)
                with T.SimdVF():
                    mask = T.simd.pset(32)
                    for col in T.serial(qp // 64):
                        acc = T.simd.alloc_local((1,), "float32")
                        acc[0] = T.simd.vdup(T.float32(0), "float32", mask)
                        for j in T.serial(ns):
                            v = T.simd.vld(tilebuf[j, col * 64])
                            w = T.simd.vld(weights[j], dist="BRC_B32")
                            acc[0] = T.simd.vadd(acc[0], T.simd.vmul(v, w, mask), mask)
                        T.simd.vsts(
                            result[col * 64],
                            T.simd.vcvt(acc[0], dtype, round="ROUND_R", sat=False, part=0),
                            mask,
                            dist="PK_B32",
                        )
                T.copy(result[:dim], out[batch, query, head, :])

    return tilelang.compile(main, target="ascend", out_idx=[-2, -1] if with_lse else -1)


@functools.lru_cache(maxsize=48)
def _dense_finish_tiled(h, g, dtype, ns, merge_heads=4, vector_cores=56):
    b = T.dynamic("batch")
    hg = h // g
    ht = hg // 64
    rows = 64 // merge_heads

    @T.prim_func
    def main(
        numerator: T.Tensor((b, 1, g, ht, ns, 64, 512), "float32"),
        stats: T.Tensor((b, 1, g, ht, ns, 64, 2), "float32"),
        out: T.Tensor((b, 1, h, 512), dtype),
    ):
        with T.Kernel(vector_cores) as bx:
            tilebuf = T.alloc_shared((ns, merge_heads, 512), "float32")
            weights = T.alloc_shared((merge_heads, 64), "float32")
            maxima = T.alloc_shared((merge_heads, 64), "float32")
            denominators = T.alloc_shared((merge_heads, 64), "float32")
            result = T.alloc_shared((merge_heads, 512), dtype)
            for task in T.serial(bx, b * g * ht * rows, vector_cores):
                batch = task // (g * ht * rows)
                group = task // (ht * rows) % g
                tile = task // rows % ht
                first = task % rows * merge_heads
                for j in T.serial(ns):
                    T.copy(
                        numerator[batch, 0, group, tile, j, first : first + merge_heads, :],
                        tilebuf[j, :, :],
                    )
                with T.SimtVF(threads=128):
                    for rr, j in T.Parallel(merge_heads, 64):
                        if j < ns:
                            maxima[rr, j] = stats[batch, 0, group, tile, j, first + rr, 0]
                            denominators[rr, j] = stats[batch, 0, group, tile, j, first + rr, 1]
                        else:
                            maxima[rr, j] = -T.infinity("float32")
                            denominators[rr, j] = 0
                with T.SimdVF():
                    mask = T.simd.update_mask(ns, 32)
                    for rr in T.serial(merge_heads):
                        values = T.simd.vld(maxima[rr, 0])
                        peak = T.simd.vdupv(T.simd.vcmax(values, mask), mask)
                        unnormalized = T.simd.vexpdif(values, peak, mask)
                        weighted = T.simd.vmul(unnormalized, T.simd.vld(denominators[rr, 0]), mask)
                        total = T.simd.vdupv(T.simd.vcadd(weighted, mask), mask)
                        normalized = T.simd.vdiv(unnormalized, total, mask)
                        T.simd.vsts(weights[rr, 0], normalized, mask)
                with T.SimdVF():
                    mask = T.simd.pset(32)
                    for rr in T.serial(merge_heads):
                        for col in T.serial(8):
                            value = T.simd.alloc_local((1,), "float32")
                            value[0] = T.simd.vdup(T.float32(0), "float32", mask)
                            for j in T.serial(ns):
                                v = T.simd.vld(tilebuf[j, rr, col * 64])
                                w = T.simd.vld(weights[rr, j], dist="BRC_B32")
                                value[0] = T.simd.vadd(value[0], T.simd.vmul(v, w, mask), mask)
                            T.simd.vsts(
                                result[rr, col * 64],
                                T.simd.vcvt(value[0], dtype, round="ROUND_R", sat=False, part=0),
                                mask,
                                dist="PK_B32",
                            )
                head = group * hg + tile * 64 + first
                T.copy(result, out[batch, 0, head : head + merge_heads, :])

    return tilelang.compile(main, target="ascend", out_idx=-1)


@T.macro
def _seg_body(
    u,
    t_lo,
    t_hi,
    headtile,
    slot,
    tiles,
    g,
    hg,
    scale,
    dtype,
    q,
    q_pe,
    keys,
    kpe,
    out,
    numerator,
    stats,
    sub,
):
    ql = T.alloc_l1((64, 576), dtype)
    kl = T.alloc_l1((128, 512), dtype)
    rl = T.alloc_l1((128, 64), dtype)
    prob = T.alloc_l1((64, 128), dtype)
    la = T.alloc_l0a((64, 128), dtype)
    lb = T.alloc_l0b((128, 128), dtype)
    l0c = T.alloc_l0c((64, 128), "float32")
    pa = T.alloc_l0a((64, 128), dtype)
    pv = T.alloc_l0c((64, 128), "float32")
    su = T.alloc_shared((32, 128), "float32")
    pu = T.alloc_shared((33, 128), dtype)
    T.annotate_layout({pu: make_ascend_compact_nz_layout(pu)})
    acc = T.alloc_shared((32, 512), "float32")
    part = T.alloc_shared((32, 128), "float32")
    mx = T.alloc_shared((32,), "float32")
    den = T.alloc_shared((32,), "float32")
    alpha = T.alloc_shared((32,), "float32")
    result = T.alloc_shared((32, 512), dtype)
    T.annotate_buffer_versions({la: 2, lb: 2, pv: 2, part: 2})
    T.annotate_buffer_versions({kl: 3, rl: 2, prob: 1, l0c: 2, su: 2, pu: 2, alpha: 2})
    T.set_mmad_direction("n")
    group = u % g
    batch = u // g
    T.copy(q[batch, 0, group, headtile * 64 : (headtile + 1) * 64, :], ql[:, :512])
    T.copy(q_pe[batch, 0, group, headtile * 64 : (headtile + 1) * 64, :], ql[:, 512:576])
    with T.SimtVF(threads=128):
        for rr, d in T.Parallel(32, 512):
            acc[rr, d] = 0
        for rr in T.Parallel(32):
            mx[rr] = -3.402823466e38
            den[rr] = 0
    for it in T.Pipelined(t_lo, t_hi, num_stages=3, annotations={"enable_offset": True}):
        with T.Stage(0):
            start = it * 128
            T.copy(keys[batch, start : start + 128, group, :], kl)
            T.copy(kpe[batch, start : start + 128, group, :], rl)
        with T.Stage(1):
            for j in T.Pipelined(4, num_stages=2):
                c = j * 128
                T.copy(ql[:, c : c + 128], la)
                T.copy(kl[:, c : c + 128], lb[:, :128])
                T.gemm(
                    la, lb[:, :128], l0c, transpose_B=True,
                    clear_accum=j == 0, unit_flag_ctrl=2,
                )
            for j in T.serial(1):
                c = j * 64
                T.copy(ql[:, 512 + c : 512 + c + 64], la[:, :64])
                T.copy(rl[:, c : c + 64], lb[:, :64])
                T.gemm(
                    la[:, :64], lb[:, :64], l0c, transpose_B=True,
                    clear_accum=False, unit_flag_ctrl=3,
                )
            T.dual_copy(l0c, su, unit_flag_ctrl=3)
            with T.SimdVF():
                mask = T.simd.pset(32)
                one = T.simd.pset(32, "PAT_VL1")
                b16 = T.simd.pset(16, "PAT_VL128")
                dst_nz = T.simd.make_ubuf_ptr(
                    T.access_ptr(pu[0, 0], "w", 33, 128), dtype
                )
                for rr in T.serial(32):
                    even, odd = T.simd.vld2(su[rr, 0], dist="DINTLV_B32")
                    z = T.simd.vmuls(even, T.float32(scale), mask)
                    upper = T.simd.vmuls(odd, T.float32(scale), mask)
                    largest = T.simd.vmax(z, upper, mask)
                    old = T.simd.vld(mx[rr], dist="BRC_B32")
                    peak = T.simd.vmax(
                        old, T.simd.vdupv(T.simd.vcmax(largest, mask), mask), mask
                    )
                    adj = T.simd.vexpdif(old, peak, mask)
                    p = T.simd.vexpdif(z, peak, mask)
                    p1 = T.simd.vexpdif(upper, peak, mask)
                    summands = T.simd.vadd(p, p1, mask)
                    ep = T.simd.vcvt(p, dtype, mask, round="ROUND_R", sat=False, part=0)
                    op = T.simd.vcvt(p1, dtype, mask, round="ROUND_R", sat=False, part=1)
                    packed = T.simd.vor(
                        T.reinterpret(ep, "uint16x128"),
                        T.reinterpret(op, "uint16x128"),
                        b16,
                    )
                    dst_nz = T.simd.vsstb(
                        T.reinterpret(packed, dtype + "x128"),
                        dst_nz, T.int32(2162689), b16, update=True,
                    )
                    dsum = T.simd.vadd(
                        T.simd.vmul(T.simd.vld(den[rr], dist="BRC_B32"), adj, mask),
                        T.simd.vcadd(summands, mask), one,
                    )
                    T.simd.vsts(mx[rr], peak, one, dist="ONEPT_B32")
                    T.simd.vsts(den[rr], dsum, one, dist="ONEPT_B32")
                    T.simd.vsts(alpha[rr], adj, one, dist="ONEPT_B32")
            T.dual_copy(pu[:32, :], prob)
        with T.Stage(2):
            T.copy(prob, pa)
            for j in T.Pipelined(4, num_stages=2):
                c = j * 128
                T.copy(kl[:, c : c + 128], lb, transpose=True)
                T.gemm(pa, lb, pv, transpose_B=True, clear_accum=True, unit_flag_ctrl=3)
                T.dual_copy(pv, part, unit_flag_ctrl=3)
                with T.SimdVF():
                    mask = T.simd.pset(32)
                    v0 = T.simd.alloc_local((1,), "float32")
                    v1 = T.simd.alloc_local((1,), "float32")
                    for rr in T.serial(32):
                        al = T.simd.vld(alpha[rr], dist="BRC_B32")
                        v0[0] = T.simd.vld(acc[rr, c])
                        T.simd.vmadd(v0[0], al, T.simd.vld(part[rr, 0]), mask)
                        T.simd.vsts(acc[rr, c], v0[0], mask)
                        v1[0] = T.simd.vld(acc[rr, c + 64])
                        T.simd.vmadd(v1[0], al, T.simd.vld(part[rr, 64]), mask)
                        T.simd.vsts(acc[rr, c + 64], v1[0], mask)
    if t_lo == 0 and t_hi == tiles:
        with T.SimdVF():
            mask = T.simd.pset(32)
            for rr in T.serial(32):
                divisor = T.simd.vld(den[rr], dist="BRC_B32")
                reciprocal = T.simd.vdiv(
                    T.simd.vdup(T.float32(1), "float32", mask), divisor, mask
                )
                for col in T.serial(8):
                    v = T.simd.vmul(T.simd.vld(acc[rr, col * 64]), reciprocal, mask)
                    T.simd.vsts(
                        result[rr, col * 64],
                        T.simd.vcvt(v, dtype, round="ROUND_R", sat=False, part=0),
                        mask, dist="PK_B32",
                    )
        first_head = group * hg + headtile * 64 + sub * 32
        T.copy(result, out[batch, 0, first_head : first_head + 32, :])
    else:
        T.copy(acc, numerator[slot, sub * 32 : (sub + 1) * 32, :])
        with T.SimtVF(threads=64):
            for rr in T.Parallel(32):
                stats[slot, (sub * 32 + rr) * 2] = mx[rr]
                stats[slot, (sub * 32 + rr) * 2 + 1] = den[rr]


@functools.lru_cache(maxsize=64)
def _dense_balanced_v2(h, g, dim, rope, dtype, scale, wide_keys, cube_cores=28, lanes=0, max_pieces=56):
    b = T.dynamic("batch")
    nk = T.dynamic("keys_or_pool")
    hg = h // g
    ht = (hg + 63) // 64
    assert ht in (1, 2), ht
    assert dim == 512 and rope == 64
    assert cube_cores % ht == 0
    L = lanes if lanes else cube_cores // ht
    grid = L * ht
    shape = (b, nk, g, 512)

    @T.prim_func
    def main(
        q: T.Tensor((b, 1, g, ht * 64, 512), dtype),
        q_pe: T.Tensor((b, 1, g, ht * 64, 64), dtype),
        keys: T.Tensor(shape, dtype),
        kpe: T.Tensor((b, nk, g, 64), dtype),
        out: T.Tensor((b, 1, h, 512), dtype),
        numerator: T.Tensor((max_pieces, 64, 512), "float32"),
        stats: T.Tensor((max_pieces, 128), "float32"),
        live_dense: T.int32,
    ):
        with T.MixedKernel(grid) as (core, sub):
            lane = core // ht
            headtile = core % ht
            tiles = live_dense // 128
            units = b * g
            q_units = units // L
            r_units = units % L
            Q = q_units * L
            r_safe = T.max(r_units, 1)
            base = L // r_safe
            rem = L % r_safe
            j = lane % r_safe
            i = lane // r_safe
            m = T.max(base + T.min(1, T.max(0, rem - j)), 1)
            u_left = Q + j
            t_lo_left = (i * tiles) // m
            t_hi_left = ((i + 1) * tiles) // m
            n_iters = q_units + T.min(1, r_units)
            for k in T.serial(n_iters):
                mask = T.min(1, T.max(0, k - q_units + 1))
                u = (lane + k * L) * (1 - mask) + u_left * mask
                t_lo = t_lo_left * mask
                t_hi = tiles * (1 - mask) + t_hi_left * mask
                _seg_body(
                    u, t_lo, t_hi, headtile, core, tiles, g, hg, scale, dtype,
                    q, q_pe, keys, kpe, out, numerator, stats, sub,
                )

    return tilelang.compile(main, target="ascend")


@functools.lru_cache(maxsize=64)
def _dense_balanced_v1(h, g, dim, rope, dtype, scale, wide_keys, cube_cores=28, lanes=0, max_pieces=56):
    b = T.dynamic("batch")
    nk = T.dynamic("keys_or_pool")
    hg = h // g
    ht = (hg + 63) // 64
    assert ht in (1, 2), ht
    assert dim == 512 and rope == 64
    assert cube_cores % ht == 0
    L = lanes if lanes else cube_cores // ht
    grid = L * ht
    shape = (b, nk, g, 512)

    @T.prim_func
    def main(
        q: T.Tensor((b, 1, g, ht * 64, 512), dtype),
        q_pe: T.Tensor((b, 1, g, ht * 64, 64), dtype),
        keys: T.Tensor(shape, dtype),
        kpe: T.Tensor((b, nk, g, 64), dtype),
        out: T.Tensor((b, 1, h, 512), dtype),
        numerator: T.Tensor((max_pieces, 64, 512), "float32"),
        stats: T.Tensor((max_pieces, 128), "float32"),
        live_dense: T.int32,
    ):
        with T.MixedKernel(grid) as (core, sub):
            lane = core // ht
            headtile = core % ht
            tiles = live_dense // 128
            units = b * g
            total = units * tiles
            lo = (lane * total) // L
            hi = ((lane + 1) * total) // L
            u_first = lo // tiles
            u_last = T.if_then_else(hi > lo, (hi - 1) // tiles, u_first - 1)
            for u in T.serial(u_first, u_last + 1):
                t_lo = T.max(lo - u * tiles, 0)
                t_hi = T.min(hi - u * tiles, tiles)
                slot = core * 2 + T.if_then_else(u == u_first, 0, 1)
                _seg_body(
                    u, t_lo, t_hi, headtile, slot, tiles, g, hg, scale, dtype,
                    q, q_pe, keys, kpe, out, numerator, stats, sub,
                )

    return tilelang.compile(main, target="ascend")


@functools.lru_cache(maxsize=48)
def _dense_finish_seg(
    h, g, dtype, max_pieces, tasks_per_job, vector_cores, slots_max=56, nsj_max=28
):
    b = T.dynamic("batch")
    hg = h // g
    ht = (hg + 63) // 64
    G = (64 + tasks_per_job - 1) // tasks_per_job
    NSJ_MAX = nsj_max
    META_LEN = 3 * nsj_max + slots_max

    @T.prim_func
    def main(
        numerator: T.Tensor((slots_max, 64, 512), "float32"),
        stats: T.Tensor((slots_max, 128), "float32"),
        meta: T.Tensor((META_LEN,), "int32"),
        out: T.Tensor((b, 1, h, 512), dtype),
        nsj: T.int32,
    ):
        with T.Kernel(vector_cores) as bx:
            meta_s = T.alloc_shared((META_LEN,), "int32")
            T.copy(meta, meta_s)
            tilebuf = T.alloc_shared((max_pieces, G, 512), "float32")
            statbuf = T.alloc_shared((max_pieces, 128), "float32")
            weights = T.alloc_shared((G, 64), "float32")
            maxima = T.alloc_shared((G, 64), "float32")
            denominators = T.alloc_shared((G, 64), "float32")
            result = T.alloc_shared((G, 512), dtype)
            for task in T.serial(bx, nsj * tasks_per_job, vector_cores):
                sj = task // tasks_per_job
                part = task % tasks_per_job
                # Adjacent chunks may overlap by one row when tasks_per_job does not
                # divide 64; both write the same deterministic values for that row.
                head0 = (part * 64) // tasks_per_job
                job = meta_s[sj]
                batch = job // (g * ht)
                rem = job % (g * ht)
                group = rem // ht
                headtile = rem % ht
                pstart = meta_s[NSJ_MAX + sj]
                cnt = meta_s[2 * NSJ_MAX + sj]
                for k in T.serial(cnt):
                    slot = meta_s[3 * NSJ_MAX + pstart + k]
                    T.copy(numerator[slot, head0 : head0 + G, :], tilebuf[k, :, :])
                    T.copy(stats[slot, :], statbuf[k, :])
                with T.SimtVF(threads=64):
                    for rr, j in T.Parallel(G, 64):
                        if j < cnt:
                            maxima[rr, j] = statbuf[j, (head0 + rr) * 2]
                            denominators[rr, j] = statbuf[j, (head0 + rr) * 2 + 1]
                        else:
                            maxima[rr, j] = -3.402823466e38
                            denominators[rr, j] = 0
                with T.SimdVF():
                    mask = T.simd.pset(32)
                    for rr in T.serial(G):
                        values = T.simd.vld(maxima[rr, 0])
                        peak = T.simd.vdupv(T.simd.vcmax(values, mask), mask)
                        unnormalized = T.simd.vexpdif(values, peak, mask)
                        weighted = T.simd.vmul(unnormalized, T.simd.vld(denominators[rr, 0]), mask)
                        total = T.simd.vdupv(T.simd.vcadd(weighted, mask), mask)
                        normalized = T.simd.vdiv(unnormalized, total, mask)
                        T.simd.vsts(weights[rr, 0], normalized, mask)
                with T.SimdVF():
                    mask = T.simd.pset(32)
                    a0 = T.simd.alloc_local((1,), "float32")
                    a1 = T.simd.alloc_local((1,), "float32")
                    a2 = T.simd.alloc_local((1,), "float32")
                    a3 = T.simd.alloc_local((1,), "float32")
                    a4 = T.simd.alloc_local((1,), "float32")
                    a5 = T.simd.alloc_local((1,), "float32")
                    a6 = T.simd.alloc_local((1,), "float32")
                    a7 = T.simd.alloc_local((1,), "float32")
                    for rr in T.serial(G):
                        a0[0] = T.simd.vdup(T.float32(0), "float32", mask)
                        a1[0] = T.simd.vdup(T.float32(0), "float32", mask)
                        a2[0] = T.simd.vdup(T.float32(0), "float32", mask)
                        a3[0] = T.simd.vdup(T.float32(0), "float32", mask)
                        a4[0] = T.simd.vdup(T.float32(0), "float32", mask)
                        a5[0] = T.simd.vdup(T.float32(0), "float32", mask)
                        a6[0] = T.simd.vdup(T.float32(0), "float32", mask)
                        a7[0] = T.simd.vdup(T.float32(0), "float32", mask)
                        for j in T.serial(cnt):
                            w = T.simd.vld(weights[rr, j], dist="BRC_B32")
                            T.simd.vmula(a0[0], T.simd.vld(tilebuf[j, rr, 0]), w, mask)
                            T.simd.vmula(a1[0], T.simd.vld(tilebuf[j, rr, 64]), w, mask)
                            T.simd.vmula(a2[0], T.simd.vld(tilebuf[j, rr, 128]), w, mask)
                            T.simd.vmula(a3[0], T.simd.vld(tilebuf[j, rr, 192]), w, mask)
                            T.simd.vmula(a4[0], T.simd.vld(tilebuf[j, rr, 256]), w, mask)
                            T.simd.vmula(a5[0], T.simd.vld(tilebuf[j, rr, 320]), w, mask)
                            T.simd.vmula(a6[0], T.simd.vld(tilebuf[j, rr, 384]), w, mask)
                            T.simd.vmula(a7[0], T.simd.vld(tilebuf[j, rr, 448]), w, mask)
                        T.simd.vsts(result[rr, 0], T.simd.vcvt(a0[0], dtype, round="ROUND_R", sat=False, part=0), mask, dist="PK_B32")
                        T.simd.vsts(result[rr, 64], T.simd.vcvt(a1[0], dtype, round="ROUND_R", sat=False, part=0), mask, dist="PK_B32")
                        T.simd.vsts(result[rr, 128], T.simd.vcvt(a2[0], dtype, round="ROUND_R", sat=False, part=0), mask, dist="PK_B32")
                        T.simd.vsts(result[rr, 192], T.simd.vcvt(a3[0], dtype, round="ROUND_R", sat=False, part=0), mask, dist="PK_B32")
                        T.simd.vsts(result[rr, 256], T.simd.vcvt(a4[0], dtype, round="ROUND_R", sat=False, part=0), mask, dist="PK_B32")
                        T.simd.vsts(result[rr, 320], T.simd.vcvt(a5[0], dtype, round="ROUND_R", sat=False, part=0), mask, dist="PK_B32")
                        T.simd.vsts(result[rr, 384], T.simd.vcvt(a6[0], dtype, round="ROUND_R", sat=False, part=0), mask, dist="PK_B32")
                        T.simd.vsts(result[rr, 448], T.simd.vcvt(a7[0], dtype, round="ROUND_R", sat=False, part=0), mask, dist="PK_B32")
                global_head = group * hg + headtile * 64 + head0
                T.copy(result, out[batch, 0, global_head : global_head + G, :])

    return tilelang.compile(main, target="ascend")


_SEG_SCHEDULE_CACHE = {}
_SEG_META_TENSORS = {}


def _schedule_entries(kind, b, g, ht, tiles, lanes, slots_max, nsj_max):
    """Return per-piece slot lists for the balanced dense scheduler.

    ``meta`` is a flat int32 table read by the vector merge kernel:
    ``[job][pstart][count][slots...]`` for the split jobs.
    """
    key = (kind, b, g, ht, tiles, lanes)
    if len(_SEG_SCHEDULE_CACHE) > 512:
        _SEG_SCHEDULE_CACHE.clear()
    if key in _SEG_SCHEDULE_CACHE:
        return _SEG_SCHEDULE_CACHE[key]
    L = lanes
    units = b * g
    pieces = {}
    if kind == "v2":
        q_units = units // L
        r_units = units % L
        Q = q_units * L
        if r_units > 0:
            base = L // r_units
            rem = L % r_units
            for lane in range(L):
                j = lane % r_units
                i = lane // r_units
                m = base + (1 if j < rem else 0)
                u = Q + j
                t_lo = (i * tiles) // m
                t_hi = ((i + 1) * tiles) // m
                if t_lo >= t_hi or (t_lo == 0 and t_hi == tiles):
                    continue
                for h in range(ht):
                    pieces.setdefault(u * ht + h, []).append(lane * ht + h)
    else:
        total = units * tiles
        for core in range(L * ht):
            lane = core // ht
            h = core % ht
            lo = (lane * total) // L
            hi = ((lane + 1) * total) // L
            if lo >= hi:
                continue
            u_first = lo // tiles
            u_last = (hi - 1) // tiles
            for u in range(u_first, u_last + 1):
                t_lo = max(lo - u * tiles, 0)
                t_hi = min(hi - u * tiles, tiles)
                if t_lo >= t_hi or (t_lo == 0 and t_hi == tiles):
                    continue
                slot = core * 2 + (0 if u == u_first else 1)
                pieces.setdefault(u * ht + h, []).append(slot)
    split_jobs = sorted(pieces)
    assert len(split_jobs) <= nsj_max, len(split_jobs)
    meta = [0] * (3 * nsj_max + slots_max)
    slots_flat = []
    pstart = 0
    for idx, job in enumerate(split_jobs):
        meta[idx] = job
        meta[nsj_max + idx] = pstart
        meta[2 * nsj_max + idx] = len(pieces[job])
        for slot in pieces[job]:
            meta[3 * nsj_max + len(slots_flat)] = slot
            slots_flat.append(slot)
        pstart += len(pieces[job])
    assert len(slots_flat) <= slots_max, len(slots_flat)
    maxp = max((len(v) for v in pieces.values()), default=0)
    entry = (meta, len(split_jobs), maxp)
    _SEG_SCHEDULE_CACHE[key] = entry
    return entry


def _pick_finish_params(
    max_pieces, nsj, vector_cores=56, slots_max=56, nsj_max=28
):
    """Pick the per-job task split that spreads merge rows over the vector cores."""
    meta_bytes = (3 * nsj_max + slots_max) * 4
    best = None
    for tpb in range(max(1, vector_cores // max(nsj, 1)), 65):
        g_heads = (64 + tpb - 1) // tpb
        ub = (
            max_pieces * g_heads * 512 * 4
            + max_pieces * 128 * 4
            + 3 * g_heads * 64 * 4
            + g_heads * 512 * 2
            + meta_bytes
            + 4096
        )
        if ub > 190000:
            continue
        waves = (nsj * tpb + vector_cores - 1) // vector_cores
        # A second wave repeats the per-task pipeline setup; price it at two rows.
        cost = (waves * g_heads + (waves - 1) * 2, waves, nsj * tpb)
        if best is None or cost < best[0]:
            best = (cost, tpb, g_heads)
    if best is None:
        return 64, 1
    return best[1], best[2]


class AscendMLADecodeKernel(Kernel, MLADecodeFwdInterface):
    """Dense Multi-Head Latent Attention decode with split-K and fused output."""

    devices = frozenset({"npu"})
    supported_archs = None

    def __init__(self, call: MLADecodeCall):
        super().__init__(device_index=call.device.index if call.device is not None else None)
        self.dtype = call.dtype
        properties = torch.npu.get_device_properties(self.device_index)
        self.cube_cores = properties.cube_core_num
        self.vector_cores = properties.vector_core_num

    def forward(self, q, q_pe, k, k_pe):
        b, h, d = q.shape
        _, sk, g, _ = k.shape
        pe = q_pe.shape[-1]
        if not (b and h and sk and d):
            return torch.zeros_like(q)
        bm = 32 if h // g <= 32 else 64
        jobs = b * g * ((h // g + bm - 1) // bm)
        # Two score vectors share one row maximum. Restrict this dispatch to
        # complete 128-key tiles so the dense kernel needs no per-lane tail mask.
        wide_keys = sk % 128 == 0 and d >= 256
        key_tile = 128 if wide_keys else 64
        ns = min(32, max(1, (96 + jobs - 1) // jobs), (sk + key_tile - 1) // key_tile)
        # If there is at least one full Cube wave, each owner can finish its
        # heads locally. This avoids spilling a wide FP32 output for a merge.
        fuse_output = jobs >= 32 and (h // g) % bm == 0 and d % 64 == 0
        if fuse_output:
            ns = 1
        direct_query = d == 512 and pe == 64 and wide_keys and (h // g) % 64 == 0
        if direct_query:
            ht = (h // g + 63) // 64
            if ht in (1, 2) and self.cube_cores % ht == 0:
                lanes = self.cube_cores // ht
                tiles = sk // 128
                units = b * g
                if tiles >= lanes and (units >= lanes or tiles >= 128):
                    return self._forward_balanced(
                        q, q_pe, k, k_pe, b, h, d, g, pe, sk, tiles, units, ht, lanes
                    )
            tiles = sk // 128
            if h // g == 64 and jobs == 1:
                ns = min(16, tiles)
            else:
                split_cap = 4 if h // g == 64 and 4 <= jobs < 16 else 8
                ns = min(split_cap, max(1, (96 + jobs - 1) // jobs), tiles)
                if jobs >= self.cube_cores * 3 or (h // g == 64 and jobs >= self.cube_cores):
                    ns = 1
                elif self.cube_cores // 2 <= jobs < self.cube_cores:
                    ns = min(
                        range(1, min(8, tiles) + 1),
                        key=lambda count: (
                            ((jobs * count + self.cube_cores - 1) // self.cube_cores)
                            * ((tiles + count - 1) // count + 2),
                            count,
                        ),
                    )
            fuse_output = ns == 1
        if direct_query:
            packed = q.reshape(b, 1, g, h // g, d).contiguous()
            packed_pe = q_pe.reshape(b, 1, g, h // g, pe).contiguous()
        else:
            packed = _qpack(q[:, None], q_pe[:, None], g)
        if d % 64 or sk % 64:
            k = F.pad(k, (0, (-d) % 64, 0, 0, 0, (-sk) % 64))
        if pe and (pe % 64 or sk % 64):
            k_pe = F.pad(k_pe, (0, (-pe) % 64, 0, 0, 0, (-sk) % 64))
        if direct_query and not fuse_output:
            ht = (h // g) // 64
            blocks = jobs * ns
            if blocks <= min(16, self.cube_cores):
                numerator = torch.empty(
                    (b, 1, g, ht, ns, 64, 512), dtype=torch.float32, device=q.device
                )
                stats = torch.empty(
                    (b, 1, g, ht, ns, 64, 2), dtype=torch.float32, device=q.device
                )
                out = torch.empty((b, 1, h, d), dtype=q.dtype, device=q.device)
                _dense_partials_direct_inline(
                    h, g, d, pe, self.dtype_str, (d + pe) ** -0.5, ns
                )(packed, packed_pe, k.contiguous(), k_pe.contiguous(), sk, numerator, stats, out)
                return out[:, 0]
        persistent = direct_query and fuse_output and jobs >= self.cube_cores * 4 and sk <= 8192
        factory = (
            (_dense_partials if persistent else _dense_partials_direct)
            if direct_query
            else _partials
        )
        run = factory(
            1,
            h,
            g,
            d,
            pe,
            self.dtype_str,
            (d + pe) ** -0.5,
            ns,
            0,
            False,
            False,
            fuse_output,
            wide_keys,
            **({"cube_cores": self.cube_cores} if persistent else {}),
        )
        if direct_query:
            args = (packed, packed_pe, k.contiguous(), k_pe.contiguous(), sk)
        else:
            args = (
                (packed, k.contiguous(), k_pe.contiguous(), sk)
                if pe
                else (packed, k.contiguous(), sk)
            )
        if fuse_output:
            return run(*args)[:, 0]
        numerator, stats = run(*args)
        if direct_query:
            if b * h >= self.vector_cores * 4:
                return _dense_finish_tiled(h, g, self.dtype_str, ns, 8, self.vector_cores)(
                    numerator, stats
                )[:, 0]
            return _dense_finish_heads(
                1, h, g, d, self.dtype_str, ns, False, False, self.vector_cores
            )(numerator, stats)[:, 0]
        return _finish(1, h, g, d, self.dtype_str, ns, False, False)(numerator, stats)[:, 0]


    def _forward_balanced(
        self, q, q_pe, k, k_pe, b, h, d, g, pe, sk, tiles, units, ht, lanes
    ):
        kind = "v2" if units >= lanes else "v1"
        hg = h // g
        slots_max = 2 * self.cube_cores
        nsj_max = self.cube_cores
        packed = q.reshape(b, 1, g, hg, d).contiguous()
        packed_pe = q_pe.reshape(b, 1, g, hg, pe).contiguous()
        kc = k.contiguous()
        kpc = k_pe.contiguous()
        out = torch.empty((b, 1, h, d), dtype=q.dtype, device=q.device)
        numerator = torch.empty((slots_max, 64, 512), dtype=torch.float32, device=q.device)
        stats = torch.empty((slots_max, 128), dtype=torch.float32, device=q.device)
        factory = _dense_balanced_v2 if kind == "v2" else _dense_balanced_v1
        factory(
            h, g, d, pe, self.dtype_str, (d + pe) ** -0.5, True,
            self.cube_cores, lanes, slots_max,
        )(packed, packed_pe, kc, kpc, out, numerator, stats, sk)
        meta, nsj, maxp = _schedule_entries(
            kind, b, g, ht, tiles, lanes, slots_max, nsj_max
        )
        if nsj:
            tensor_key = (kind, b, g, ht, tiles, lanes, self.device_index)
            meta_t = _SEG_META_TENSORS.get(tensor_key)
            if meta_t is None:
                if len(_SEG_META_TENSORS) > 512:
                    _SEG_META_TENSORS.clear()
                meta_t = torch.tensor(meta, dtype=torch.int32, device=q.device)
                _SEG_META_TENSORS[tensor_key] = meta_t
            tpb, _ = _pick_finish_params(maxp, nsj, self.vector_cores, slots_max, nsj_max)
            _dense_finish_seg(
                h, g, self.dtype_str, maxp, tpb, self.vector_cores,
                slots_max, nsj_max,
            )(numerator, stats, meta_t, out, nsj)
        return out[:, 0]


register_kernel_type("MLADecodeWithKVCacheFwdOp", "ascend", AscendMLADecodeKernel)
