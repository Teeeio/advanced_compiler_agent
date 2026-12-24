"""A5 row and outer/inner Amax, limited to the four contiguous 16-bit workloads."""

from functools import lru_cache

import tilelang
import tilelang.ascend.language as T


@T.macro
def _reduce(x, y, batch: int, outer: int, inner: int, dtype: str, compact: bool):
    # Signed raw bits order positive values above negatives; negatives run in
    # reverse order. Detect NaNs of either sign without widening to float32.
    with T.SimdVF():
        mask = T.simd.pset(16)
        one = T.simd.pset(16, "PAT_VL1")
        bits = T.simd.vdup(T.int16(32767), "int16")
        inf = T.int16(31744 if dtype == "float16" else 32640)
        neg_inf = T.uint16(64512 if dtype == "float16" else 65408)
        for r in T.serial(batch):
            hi = T.simd.alloc_local(2, "int16")
            lo = T.simd.alloc_local(2, "int16")
            mag = T.simd.alloc_local(2, "uint16" if compact else "int16")
            for j in T.unroll(2):
                hi[j] = T.simd.vdup(T.int16(-32768), "int16")
                lo[j] = bits
                if compact:
                    mag[j] = T.simd.vdup(T.uint16(0), "uint16")
                else:
                    mag[j] = T.simd.vdup(T.int16(0), "int16")
            for a in T.serial(outer):
                for i in T.serial(inner // 256):
                    for j in T.unroll(2):
                        v = T.reinterpret(T.simd.vld(x[a, r, i * 256 + j * 128]), "int16x128")
                        hi[j] = T.simd.vmax(hi[j], v, mask)
                        lo[j] = T.simd.vmin(lo[j], v, mask)
                        if compact:
                            mag[j] = T.simd.vmax(mag[j], T.reinterpret(v, "uint16x128"), mask)
                        else:
                            mag[j] = T.simd.vmax(mag[j], T.simd.vand(v, bits, mask), mask)
            if compact:
                # One horizontal reduction. Positive NaNs already sort above infinity.
                mx = T.simd.vmax(hi[0], hi[1], mask)
                mn = T.simd.vmin(lo[0], lo[1], mask)
                u = T.simd.vmax(mag[0], mag[1], mask)
                neg = T.simd.vcmps(mx, T.int16(0), mask, op="lt")
                key = T.simd.vsel(T.simd.vxor(mn, bits, mask), mx, neg)
                ordered = T.simd.vsel(bits, key, T.simd.vcmps(u, neg_inf, mask, op="gt"))
                top = T.simd.vcmax(ordered, mask)
                result = T.simd.vsel(T.simd.vxor(top, bits, mask), top,
                                     T.simd.vcmps(top, T.int16(0), mask, op="lt"))
            else:
                high = T.simd.vcmax(T.simd.vmax(hi[0], hi[1], mask), mask)
                low = T.simd.vcmin(T.simd.vmin(lo[0], lo[1], mask), mask)
                magnitude = T.simd.vcmax(T.simd.vmax(mag[0], mag[1], mask), mask)
                best = T.simd.vsel(low, high, T.simd.vcmps(high, T.int16(0), mask, op="lt"))
                result = T.simd.vsel(bits, best, T.simd.vcmps(magnitude, inf, mask, op="gt"))
            T.simd.vsts(y[r, 0], T.reinterpret(result, dtype + "x128"), one, extent=1)


def make(rows, cols, dtype, variant):
    if (rows, cols, dtype) not in {
        (64, 32768, "bfloat16"),
        (128, 16384, "float16"),
        (2048, 4096, "bfloat16"),
        (2048, 4096, "float16"),
    } or variant not in {"pair", "compact"}:
        raise ValueError("unexpected shape, dtype or variant")
    outer = 4 if rows == 128 else 1
    inner = cols // outer
    batch = {64: 2, 128: 4, 2048: 8}[rows]
    compact = variant == "compact"
    blocks = min(52 if compact else 56, rows // batch)
    steps = (rows // batch + blocks - 1) // blocks

    @T.prim_func
    def main(X: T.Tensor((outer, rows, inner), dtype), Y: T.Tensor((rows, 1), dtype)):
        with T.Kernel(blocks) as bx:
            x = T.alloc_shared((outer, batch, inner), dtype)
            y = T.alloc_shared((batch, 16), dtype)
            if steps == 1:
                row = bx * batch
                T.copy(X[:, row : row + batch, :], x)
                _reduce(x, y, batch, outer, inner, dtype, compact)
                T.copy(y[:, :1], Y[row : row + batch, :], l2_cache_ctrl=0)
            else:
                T.annotate_buffer_versions({x: 2, y: 2})
                for step in T.Pipelined(steps, num_stages=2):
                    row = (step * blocks + bx) * batch
                    if row < rows:
                        T.copy(X[:, row : row + batch, :], x)
                        _reduce(x, y, batch, outer, inner, dtype, compact)
                        T.copy(y[:, :1], Y[row : row + batch, :], l2_cache_ctrl=0)
    return main


@lru_cache(maxsize=16)
def build(rows, cols, dtype, variant):
    """Pass the original contiguous input; no pre-transpose for reduction on (0,2)."""
    kernel = tilelang.compile(make(rows, cols, dtype, variant), target="ascend", out_idx=[1])
    outer = 4 if rows == 128 else 1

    def call(x):
        return kernel(x.view(outer, rows, cols // outer)).view(rows)

    return call
