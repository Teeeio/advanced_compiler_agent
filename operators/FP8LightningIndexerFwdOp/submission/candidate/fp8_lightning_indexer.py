"""Ascend 950 FP8 lightning indexer, adapted to the team Kernel interface."""

import functools

import tilelang
import tilelang.ascend.language as T
import torch
import torch.nn.functional as F

from tileops.backend import register_kernel_type
from tileops.kernels.attention.fp8_lightning_indexer import (
    FP8LightningIndexerCall,
    FP8LightningIndexerFwdInterface,
)
from tileops.kernels.kernel_base import Kernel


@functools.lru_cache(maxsize=32)
def _scores(batch, seq, sk, heads, groups, dim):
    # The Cube yields one row of head scores per key. Each Vector subblock
    # reduces half the keys, keeping per-head scores out of global memory.
    bc, bh = 128, 64
    hg = heads // groups
    hp = (hg + bh - 1) // bh * bh
    kp = (sk + bc - 1) // bc * bc
    dp = (dim + 31) // 32 * 32
    mad = dp if dp <= 128 else (64 if dp % 64 == 0 else 32)
    nt = kp // bc
    query_jobs = batch * seq * groups
    splits = min(nt, max(1, (64 + query_jobs - 1) // query_jobs))
    jobs = query_jobs * splits
    grid = min(32, jobs)
    fp8 = "float8_e4m3fn"

    @T.prim_func
    def main(
        q: T.Tensor((batch, seq, groups, hp, dp), fp8),
        k: T.Tensor((batch, kp, groups, dp), fp8),
        scales: T.Tensor((batch, kp, groups), "float32"),
        weights: T.Tensor((seq, groups, hp), "float32"),
        starts: T.Tensor((seq,), "int32"),
        ends: T.Tensor((seq,), "int32"),
        output: T.Tensor((batch, seq, sk, groups), "float32"),
    ):
        with T.MixedKernel(grid) as (bx, sub):
            keys = T.alloc_l1((bc, dp), fp8)
            queries = T.alloc_l1((bh, dp), fp8)
            a = T.alloc_l0a((bc, mad), fp8)
            b = T.alloc_l0b((bh, mad), fp8)
            c = T.alloc_l0c((bc, bh), "float32")
            dots = T.alloc_shared((bc // 2, bh), "float32")
            w = T.alloc_shared((bh,), "float32")
            scale = T.alloc_shared((bc // 2,), "float32")
            sums = T.alloc_shared((bc // 2,), "float32")
            T.annotate_buffer_versions({keys: 2, a: 2, b: 2, c: 2, dots: 2, scale: 2, sums: 2})
            for job in T.serial(bx, jobs, grid):
                query_job = job // splits
                bi = query_job // (groups * seq)
                qi = query_job // groups % seq
                g = query_job % groups
                split = job % splits
                first = T.max(0, starts[qi])
                last = T.min(sk, ends[qi])
                first_tile = first // bc
                num_tiles = T.if_then_else(last > first, T.ceildiv(last, bc) - first_tile, 0)
                begin = first_tile + num_tiles * split // splits
                end = first_tile + num_tiles * (split + 1) // splits
                if hp == bh:
                    T.copy(q[bi, qi, g, :, :], queries)
                    T.copy(weights[qi, g, :], w)
                for key_tile in T.Pipelined(begin, end, num_stages=2):
                    start = key_tile * bc
                    T.copy(k[bi, start : start + bc, g, :], keys)
                    T.copy(
                        scales[
                            bi,
                            start + sub * (bc // 2) : start + (sub + 1) * (bc // 2),
                            g,
                        ],
                        scale,
                    )
                    for head_tile in T.serial(hp // bh):
                        h = head_tile * bh
                        if hp != bh:
                            T.copy(q[bi, qi, g, h : h + bh, :], queries)
                            T.copy(weights[qi, g, h : h + bh], w)
                        if dp == mad:
                            T.copy(keys, a)
                            T.copy(queries, b)
                            T.gemm(a, b, c, transpose_B=True, clear_accum=True)
                        else:
                            for j in T.serial(dp // mad):
                                col = j * mad
                                T.copy(keys[:, col : col + mad], a)
                                T.copy(queries[:, col : col + mad], b)
                                T.gemm(a, b, c, transpose_B=True, clear_accum=j == 0)
                        T.dual_copy(c, dots)
                        with T.SimdVF():
                            mask = T.simd.pset(32)
                            one = T.simd.pset(32, "PAT_VL1")
                            ws = T.simd.vld(w[0])
                            for row in T.serial(bc // 2):
                                z = T.simd.vmul(
                                    T.simd.vld(dots[row, 0]),
                                    T.simd.vld(scale[row], dist="BRC_B32"),
                                    mask,
                                )
                                val = T.simd.vcadd(
                                    T.simd.vmul(T.simd.vmaxs(z, T.float32(0), mask), ws, mask),
                                    mask,
                                )
                                if head_tile == 0:
                                    T.simd.vsts(sums[row], val, one, dist="ONEPT_B32")
                                else:
                                    prev = T.simd.vld(sums[row], dist="BRC_B32")
                                    T.simd.vsts(
                                        sums[row],
                                        T.simd.vadd(prev, val, one),
                                        one,
                                        dist="ONEPT_B32",
                                    )
                    with T.SimtVF(threads=64):
                        for r in T.Parallel(bc // 2):
                            pos = start + sub * (bc // 2) + r
                            if first <= pos and pos < last:
                                output[bi, qi, pos, g] = sums[r]

    return tilelang.compile(main, target="ascend", out_idx=[])


@functools.lru_cache(maxsize=32)
def _fold_key_sign(rows):
    # Each 32-bit word holds four e4m3fn values. A vector covers two keys.
    block = 256 if rows % 256 == 0 else 64
    jobs = rows // block
    grid = min(jobs, 56)

    @T.prim_func
    def main(
        key: T.Tensor((rows, 32), "int32"),
        scale: T.Tensor((rows,), "float32"),
        adjusted: T.Tensor((rows, 32), "int32"),
        magnitude: T.Tensor((rows,), "float32"),
    ):
        with T.Kernel(grid) as bx:
            data = T.alloc_shared((block, 32), "int32")
            result = T.alloc_shared((block, 32), "int32")
            factors = T.alloc_shared((block,), "float32")
            absolute = T.alloc_shared((block,), "float32")
            T.annotate_buffer_versions({data: 2, factors: 2, result: 2, absolute: 2})
            for step in T.Pipelined(T.ceildiv(jobs - bx, grid), num_stages=2):
                begin = (step * grid + bx) * block
                T.copy(key[begin : begin + block, :], data)
                T.copy(scale[begin : begin + block], factors)
                with T.SimdVF():
                    mask = T.simd.pset(32)
                    columns = T.simd.vci(0, "int32")
                    low = T.simd.vcmps(columns, T.int32(32), mask, op="lt")
                    # 0x80808080 toggles each FP8 sign bit independently.
                    signs = T.simd.vdup(T.int32(-2139062144), "int32")
                    for j in T.serial(block // 64):
                        factors_v = T.simd.vld(factors[j * 64])
                        T.simd.vsts(absolute[j * 64], T.simd.vabs(factors_v, mask), mask)
                    for j in T.serial(block // (2 * 1)):
                        for u in T.Unroll(1, explicit=True):
                            row = (j * 1 + u) * 2
                            sa = T.simd.vld(factors[row], dist="BRC_B32")
                            sb = T.simd.vld(factors[row + 1], dist="BRC_B32")
                            s = T.simd.vsel(sa, sb, low)
                            negative = T.simd.vcmps(s, T.float32(0), mask, op="lt")
                            words = T.simd.vld(data[row, 0])
                            flipped = T.simd.vxor(words, signs, mask)
                            T.simd.vsts(result[row, 0], T.simd.vsel(flipped, words, negative), mask)
                T.copy(result, adjusted[begin : begin + block, :])
                T.copy(absolute, magnitude[begin : begin + block])

    return tilelang.compile(main, target="ascend", out_idx=[])


def _key_block(heads, dim, keys):
    if _wide_queries(heads, dim, keys):
        return 64
    return 256


def _chunk_queries(heads, dim, keys):
    return heads == 32 and dim == 64 and 4096 <= keys < 16384


def _wide_queries(heads, dim, keys):
    return heads == 64 and dim == 128 and keys >= 4096


@functools.lru_cache(maxsize=32)
def _scores_queries(batch, seq, sk, heads, dim):
    wide = _wide_queries(heads, dim, sk)
    bc = _key_block(heads, dim, sk)
    bq = 4 if wide else 2
    # Interleave four independent head sums on the narrow key tiles.
    lanes = 4 if bc == 64 else 2
    depth = 4 if bc == 64 else 2
    chunk = _chunk_queries(heads, dim, sk)
    pad_size = 512 if chunk else 1024
    # Use more query rows per tile for intermediate 32-head contexts.
    if chunk and sk < 16384:
        bq = 4
    bm = bq * heads
    kp = (sk + bc - 1) // bc * bc
    jobs = batch * (seq // bq)
    grid = min(28, jobs)
    tiles = kp // bc
    # Traverse one panel of keys for every assigned query group.
    # The same scales stay resident across those groups.
    panels = wide and batch == 1 and tiles % 128 == 0
    step = 128 if panels else tiles
    scale_rows = step * bc if panels else bc
    scale_depth = 1 if panels else depth
    # Partition the flattened (query group, key tile) space. Using
    # quotient and remainder keeps the intermediate products small.
    per_core, extra = divmod(jobs * tiles, grid)
    fp8 = "float8_e4m3fn"

    @T.prim_func
    def main(
        q: T.Tensor((batch, seq * heads, dim), fp8),
        k: T.Tensor((batch, kp, dim), fp8),
        scales: T.Tensor((batch, kp), "float32"),
        weights: T.Tensor((seq, heads), "float32"),
        starts: T.Tensor((seq,), "int32"),
        ends: T.Tensor((seq,), "int32"),
        output: T.Tensor((batch, seq, sk), "float32"),
    ):
        with T.MixedKernel(grid) as (bx, sub):
            T.set_mmad_direction("n")
            pad = T.alloc_shared((pad_size,), "float32")
            if wide or chunk:
                T.fill(pad, T.float32(-float("inf")))
            queries = T.alloc_l1((bm, dim), fp8)
            keys = T.alloc_l1((bc, dim), fp8)
            a = T.alloc_l0a((bm, dim), fp8)
            b = T.alloc_l0b((bc, dim), fp8)
            c = T.alloc_l0c((bm, bc), "float32")
            dots = T.alloc_shared((bm // 2, bc), "float32")
            w = T.alloc_shared((bq, heads), "float32")
            row_starts = T.alloc_shared((bq,), "int32")
            row_ends = T.alloc_shared((bq,), "int32")
            scale = T.alloc_shared((scale_rows,), "float32")
            sums = T.alloc_shared((bq // 2, bc), "float32")
            T.annotate_buffer_versions({keys: depth, b: depth, c: depth, dots: depth, scale: scale_depth, sums: depth})
            from_tile = per_core * bx + (extra * bx) // grid
            to_tile = per_core * (bx + 1) + (extra * (bx + 1)) // grid
            first_job = from_tile // tiles
            pieces = T.ceildiv(to_tile, tiles) - first_job if wide else T.ceildiv(jobs - bx, grid)
            for panel in T.serial(tiles // step):
                base = panel * step
                if panels:
                    T.copy(scales[0, base * bc : (base + step) * bc], scale)
                for shard in T.serial(pieces):
                    # Pair early and late queries to balance causal windows.
                    index = first_job + shard
                    tile_lo = T.max(0, from_tile - index * tiles) if wide else 0
                    tile_hi = T.min(tiles, to_tile - index * tiles) if wide else tiles
                    if panels:
                        tile_lo = T.max(base, tile_lo)
                        tile_hi = T.max(tile_lo, T.min(base + step, tile_hi))
                    paired = index // 2 + (index % 2) * (jobs - 1 - 2 * (index // 2))
                    job = paired if wide else bx + shard * grid
                    bi = 0 if batch == 1 else job // (seq // bq)
                    qi = job * bq if batch == 1 else job % (seq // bq) * bq
                    first = T.alloc_var("int32")
                    last = T.alloc_var("int32")
                    first = sk
                    last = 0
                    for qoff in T.serial(bq):
                        lo = T.max(0, starts[qi + qoff])
                        hi = T.min(sk, ends[qi + qoff])
                        if lo < hi:
                            first = T.min(first, lo)
                            last = T.max(last, hi)
                    stripe_start = T.min(sk, tile_lo * bc)
                    stripe_end = T.min(sk, tile_hi * bc)
                    begin = T.max(tile_lo, T.min(first // bc, tile_hi))
                    count = T.max(0, T.min(tile_hi, T.ceildiv(last, bc)) - begin)
                    # Only write padding owned by this core. Mask the boundary
                    # tiles per row after the head reduction.
                    if wide or chunk:
                        for qr in T.serial(bq // 2):
                            out_row = qi + sub * (bq // 2) + qr
                            left = T.min(sk, begin * bc)
                            right = T.min(sk, (begin + count) * bc)
                            for block in T.serial(T.ceildiv(left - stripe_start, pad_size)):
                                offset = stripe_start + block * pad_size
                                length = T.min(pad_size, left - offset)
                                T.copy(pad[:length], output[bi, out_row, offset : offset + length])
                            for block in T.serial(T.ceildiv(stripe_end - right, pad_size)):
                                offset = right + block * pad_size
                                length = T.min(pad_size, stripe_end - offset)
                                T.copy(pad[:length], output[bi, out_row, offset : offset + length])
                    T.copy(q[bi, qi * heads : (qi + bq) * heads, :], queries)
                    T.copy(weights[qi : qi + bq, :], w)
                    T.copy(starts[qi : qi + bq], row_starts)
                    T.copy(ends[qi : qi + bq], row_ends)
                    T.copy(queries, a)
                    for key_tile in T.Pipelined(begin, begin + count, num_stages=depth):
                        start = key_tile * bc
                        T.copy(k[bi, start : start + bc, :], keys)
                        if not panels:
                            T.copy(scales[bi, start : start + bc], scale)
                        T.copy(keys, b)
                        sc_start = (key_tile - base) * bc if panels else 0
                        T.gemm(a, b, c, transpose_B=True, clear_accum=True, unit_flag_ctrl=3)
                        T.dual_copy(c, dots, unit_flag_ctrl=3)
                        with T.SimdVF():
                            mask = T.simd.pset(32)
                            partial = T.simd.alloc_local((bq // 2, bc // 64, lanes), "float32")
                            sc = T.simd.alloc_local(bc // 64, "float32")
                            values = T.simd.alloc_local((lanes, bq // 2, bc // 64), "float32")
                            head_weights = T.simd.alloc_local((lanes, bq // 2), "float32")
                            for part in T.Unroll(bc // 64, explicit=True):
                                sc[part] = T.simd.vld(scale[sc_start + part * 64])
                            for qr in T.Unroll(bq // 2, explicit=True):
                                for part in T.Unroll(bc // 64, explicit=True):
                                    for u in T.Unroll(lanes, explicit=True):
                                        partial[qr, part, u] = T.simd.vdup(T.float32(0), "float32")
                            for hgroup in T.serial(heads // lanes):
                                for lane in T.Unroll(lanes, explicit=True):
                                    head = hgroup * lanes + lane
                                    for qr in T.Unroll(bq // 2, explicit=True):
                                        head_weights[lane, qr] = T.simd.vld(
                                            w[sub * (bq // 2) + qr, head], dist="BRC_B32"
                                        )
                                        for part in T.Unroll(bc // 64, explicit=True):
                                            values[lane, qr, part] = T.simd.vld(
                                                dots[qr * heads + head, part * 64]
                                            )
                                if not wide:
                                    for lane in T.Unroll(lanes, explicit=True):
                                        for qr in T.Unroll(bq // 2, explicit=True):
                                            for part in T.Unroll(bc // 64, explicit=True):
                                                values[lane, qr, part] = T.simd.vmul(
                                                    values[lane, qr, part], sc[part], mask
                                                )
                                for lane in T.Unroll(lanes, explicit=True):
                                    for qr in T.Unroll(bq // 2, explicit=True):
                                        for part in T.Unroll(bc // 64, explicit=True):
                                            values[lane, qr, part] = T.simd.vrelu(
                                                values[lane, qr, part], mask
                                            )
                                for lane in T.Unroll(lanes, explicit=True):
                                    for qr in T.Unroll(bq // 2, explicit=True):
                                        for part in T.Unroll(bc // 64, explicit=True):
                                            T.simd.vmula(
                                                partial[qr, part, lane],
                                                values[lane, qr, part],
                                                head_weights[lane, qr],
                                                mask,
                                            )
                            invalid = T.simd.vdup(T.float32(-float("inf")), "float32")
                            for qr in T.Unroll(bq // 2, explicit=True):
                                lo = T.simd.vld(row_starts[sub * (bq // 2) + qr], dist="BRC_B32")
                                hi = T.simd.vld(row_ends[sub * (bq // 2) + qr], dist="BRC_B32")
                                for part in T.Unroll(bc // 64, explicit=True):
                                    acc = T.simd.vadd(partial[qr, part, 0], partial[qr, part, 1], mask)
                                    if lanes == 4:
                                        other = T.simd.vadd(partial[qr, part, 2], partial[qr, part, 3], mask)
                                        acc = T.simd.vadd(acc, other, mask)
                                    if wide:
                                        acc = T.simd.vmul(acc, sc[part], mask)
                                    pos = T.simd.vci(start + part * 64, "int32")
                                    acc = T.simd.vsel(acc, invalid, T.simd.vcmp(pos, lo, mask, op="ge"))
                                    acc = T.simd.vsel(acc, invalid, T.simd.vcmp(pos, hi, mask, op="lt"))
                                    T.simd.vsts(sums[qr, part * 64], acc, mask)
                        for qr in T.serial(bq // 2):
                            out_q = qi + sub * (bq // 2) + qr
                            width = T.min(bc, sk - start)
                            T.copy(sums[qr, :width], output[bi, out_q, start : start + width])

    return tilelang.compile(main, target="ascend", out_idx=[])


class AscendFP8LightningIndexerKernel(Kernel, FP8LightningIndexerFwdInterface):
    """Ascend 950 FP8 index scores; use key-tile partitioning for wide queries."""

    devices = frozenset({"npu"})
    supported_archs = None

    def __init__(self, call: FP8LightningIndexerCall):
        super().__init__(device_index=call.device.index if call.device is not None else None)
        self.call = call
        self.clean_logits = call.clean_logits
        self.dtype = torch.float8_e4m3fn

    def forward(self, IndexQ, IndexK, IndexKScale, Weights, Starts, Ends):
        b, s, h, d = IndexQ.shape
        _, n, g, _ = IndexK.shape
        if not (b and s and n):
            return torch.empty((b, s, n, g), device=IndexQ.device, dtype=torch.float32)
        if g == 1 and h in (32, 64) and d in (64, 128) and s % 4 == 0:
            wide = _wide_queries(h, d, n)
            bc = _key_block(h, d, n)
            kp = (n + bc - 1) // bc * bc
            key = IndexK
            scale = IndexKScale
            if n % bc:
                key = F.pad(key.view(torch.uint8), (0, 0, 0, 0, 0, (-n) % bc)).view(IndexK.dtype)
                scale = F.pad(scale, (0, 0, 0, (-n) % bc))
            shape = (b, s, n, 1)
            output = (
                torch.full(shape, -torch.inf, dtype=torch.float32, device=IndexQ.device)
                if self.clean_logits and not (wide or _chunk_queries(h, d, n))
                else torch.empty(shape, dtype=torch.float32, device=IndexQ.device)
            )
            if wide:
                # Fold each scale's sign into its FP8 key. This lets us apply
                # its magnitude just once, after reducing all heads.
                if key.storage_offset() % 4 == 0:
                    words = key.reshape(-1, 128).view(torch.int32)
                    adjusted = torch.empty_like(words)
                    absolute = torch.empty_like(scale)
                    _fold_key_sign(b * kp)(words, scale.reshape(-1), adjusted, absolute.reshape(-1))
                    key = adjusted.view(key.dtype)
                    scale = absolute
                else:
                    sign = (scale < 0).to(torch.uint8).mul_(128).unsqueeze(-1)
                    key = torch.bitwise_xor(key.view(torch.uint8), sign).view(key.dtype)
                    scale = scale.abs()
            _scores_queries(b, s, n, h, d)(
                IndexQ.reshape(b, s * h, d),
                key.reshape(b, kp, d),
                scale.reshape(b, kp),
                Weights,
                Starts,
                Ends,
                output.reshape(b, s, n),
            )
            return output
        hg = h // g
        q = IndexQ.reshape(b, s, g, hg, d)
        w = Weights.reshape(s, g, hg)
        key = IndexK
        scale = IndexKScale
        if d % 32 or hg % 64:
            q = F.pad(q.view(torch.uint8), (0, (-d) % 32, 0, (-hg) % 64)).view(IndexQ.dtype)
        if hg % 64:
            w = F.pad(w, (0, (-hg) % 64))
        if n % 128 or d % 32:
            key = F.pad(key.view(torch.uint8), (0, (-d) % 32, 0, 0, 0, (-n) % 128)).view(
                IndexK.dtype
            )
        if n % 128:
            scale = F.pad(scale, (0, 0, 0, (-n) % 128))
        shape = (b, s, n, g)
        output = (
            torch.full(shape, -torch.inf, dtype=torch.float32, device=IndexQ.device)
            if self.clean_logits
            else torch.empty(shape, dtype=torch.float32, device=IndexQ.device)
        )
        _scores(b, s, n, h, g, d)(q, key, scale, w, Starts, Ends, output)
        return output


register_kernel_type("FP8LightningIndexerFwdOp", "ascend", AscendFP8LightningIndexerKernel)
