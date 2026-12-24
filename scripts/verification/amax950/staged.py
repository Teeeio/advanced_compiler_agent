"""A5 Amax with staged reads and a single horizontal reduction per output."""

from functools import lru_cache

import tilelang
import tilelang.ascend.language as T


@T.macro
def _segment(x, partial, slot, batch: int, width: int, dtype: str):
    with T.SimdVF():
        mask = T.simd.pset(16)
        bits = T.simd.vdup(T.int16(32767), "int16")
        neg_inf = T.uint16(64512 if dtype == "float16" else 65408)
        for r in T.serial(batch):
            high = T.simd.alloc_local(2, "int16")
            low = T.simd.alloc_local(2, "int16")
            umax = T.simd.alloc_local(2, "uint16")
            for j in T.unroll(2):
                high[j] = T.simd.vdup(T.int16(-32768), "int16")
                low[j] = bits
                umax[j] = T.simd.vdup(T.uint16(0), "uint16")
            for i in T.serial(width // 256):
                for j in T.unroll(2):
                    raw = T.simd.vld(x[r, i * 256 + j * 128])
                    v = T.reinterpret(raw, "int16x128")
                    high[j] = T.simd.vmax(high[j], v, mask)
                    low[j] = T.simd.vmin(low[j], v, mask)
                    umax[j] = T.simd.vmax(umax[j], T.reinterpret(raw, "uint16x128"), mask)
            hi = T.simd.vmax(high[0], high[1], mask)
            lo = T.simd.vmin(low[0], low[1], mask)
            u = T.simd.vmax(umax[0], umax[1], mask)
            # For all-negative lanes use the reversed order. Positive NaNs
            # already rank above +inf; a negative NaN dominates unsigned max.
            negative = T.simd.vcmps(hi, T.int16(0), mask, op="lt")
            ordered = T.simd.vsel(T.simd.vxor(lo, bits, mask), hi, negative)
            key = T.simd.vsel(bits, ordered, T.simd.vcmps(u, neg_inf, mask, op="gt"))
            T.simd.vsts(partial[slot, r, 0], key, mask)


@T.macro
def _finish(partial, y, group, batch: int, dtype: str):
    with T.SimdVF():
        mask = T.simd.pset(16)
        one = T.simd.pset(16, "PAT_VL1")
        bits = T.simd.vdup(T.int16(32767), "int16")
        for r in T.serial(batch):
            a = T.simd.vld(partial[group * 4, r, 0])
            b = T.simd.vld(partial[group * 4 + 1, r, 0])
            c = T.simd.vld(partial[group * 4 + 2, r, 0])
            d = T.simd.vld(partial[group * 4 + 3, r, 0])
            left = T.simd.vmax(a, b, mask)
            right = T.simd.vmax(c, d, mask)
            best = T.simd.vcmax(T.simd.vmax(left, right, mask), mask)
            neg = T.simd.vcmps(best, T.int16(0), mask, op="lt")
            result = T.simd.vsel(T.simd.vxor(best, bits, mask), best, neg)
            T.simd.vsts(y[r, 0], T.reinterpret(result, dtype + "x128"), one, extent=1)


def make(rows, cols, dtype, variant):
    if (rows, cols, dtype) not in {(64, 32768, "bfloat16"), (128, 16384, "float16")}:
        raise ValueError("unsupported Amax case")
    blocks = {"stripe": 32, "wide": 56}[variant]
    batch = rows // 32 if blocks == 32 else 1
    groups = (rows // batch + blocks - 1) // blocks
    width = cols // 4
    shape = (4, rows, width) if rows == 128 else (1, rows, cols)

    @T.prim_func
    def main(X: T.Tensor(shape, dtype), Y: T.Tensor((rows, 1), dtype)):
        with T.Kernel(blocks) as bx:
            x = T.alloc_shared((batch, width), dtype)
            partial = T.alloc_shared((groups * 4, batch, 128), "int16")
            y = T.alloc_shared((batch, 16), dtype)
            T.annotate_buffer_versions({x: 2})
            for step in T.Pipelined(groups * 4, num_stages=2):
                row = (step // 4 * blocks + bx) * batch
                if row < rows:
                    if rows == 128:
                        T.copy(X[step % 4, row : row + batch, :], x)
                    else:
                        start = step % 4 * width
                        T.copy(X[0, row : row + batch, start : start + width], x)
                    _segment(x, partial, step, batch, width, dtype)
            for g in T.serial(groups):
                row = (g * blocks + bx) * batch
                if row < rows:
                    _finish(partial, y, g, batch, dtype)
                    T.copy(y[:, :1], Y[row : row + batch, :], l2_cache_ctrl=0)

    return main


@lru_cache(maxsize=4)
def build(rows, cols, dtype, variant):
    kernel = tilelang.compile(make(rows, cols, dtype, variant), target="ascend", out_idx=[1])
    shape = (4, rows, cols // 4) if rows == 128 else (1, rows, cols)

    def call(x):
        return kernel(x.view(shape)).view(rows)

    return call
