"""Short Amax ablations against the R42 compact and stream routes."""
from functools import lru_cache

import tilelang
import tilelang.ascend.language as T
from stream import _stream_segment


@T.macro
def _wb_long(x, y, offset, batch: int, packed: bool):
    # R42 compact ordering: signed extrema plus unsigned negative-NaN detection.
    with T.SimdVF():
        mask = T.simd.pset(16)
        one = T.simd.pset(16, "PAT_VL1")
        bits = T.simd.vdup(T.int16(32767), "int16")
        for r in T.serial(batch):
            hi = T.simd.alloc_local(2, "int16")
            lo = T.simd.alloc_local(2, "int16")
            mag = T.simd.alloc_local(2, "uint16")
            for j in T.unroll(2):
                hi[j] = T.simd.vdup(T.int16(-32768), "int16")
                lo[j] = bits
                mag[j] = T.simd.vdup(T.uint16(0), "uint16")
            for i in T.serial(128):
                for j in T.unroll(2):
                    v = T.reinterpret(T.simd.vld(x[0, r, i * 256 + j * 128]), "int16x128")
                    hi[j] = T.simd.vmax(hi[j], v, mask)
                    lo[j] = T.simd.vmin(lo[j], v, mask)
                    mag[j] = T.simd.vmax(mag[j], T.reinterpret(v, "uint16x128"), mask)
            mx = T.simd.vmax(hi[0], hi[1], mask)
            mn = T.simd.vmin(lo[0], lo[1], mask)
            u = T.simd.vmax(mag[0], mag[1], mask)
            neg = T.simd.vcmps(mx, T.int16(0), mask, op="lt")
            key = T.simd.vsel(T.simd.vxor(mn, bits, mask), mx, neg)
            ordered = T.simd.vsel(bits, key, T.simd.vcmps(u, T.uint16(65408), mask, op="gt"))
            top = T.simd.vcmax(ordered, mask)
            result = T.simd.vsel(T.simd.vxor(top, bits, mask), top,
                                 T.simd.vcmps(top, T.int16(0), mask, op="lt"))
            if packed:
                T.simd.vsts(y[r], T.reinterpret(result, "bfloat16x128"), one, "ONEPT_B16", extent=1)
            else:
                T.simd.vsts(y[offset + r, 0], T.reinterpret(result, "bfloat16x128"), one, extent=1)


@T.macro
def _wb_finish(partial, y):
    with T.SimdVF():
        mask = T.simd.pset(16)
        one = T.simd.pset(16, "PAT_VL1")
        bits = T.simd.vdup(T.int16(32767), "int16")
        for r in T.serial(4):
            a = T.simd.vld(partial[0, r, 0])
            b = T.simd.vld(partial[1, r, 0])
            left = T.simd.vmax(a, b, mask)
            c = T.simd.vld(partial[2, r, 0])
            d = T.simd.vld(partial[3, r, 0])
            right = T.simd.vmax(c, d, mask)
            best = T.simd.vcmax(T.simd.vmax(left, right, mask), mask)
            neg = T.simd.vcmps(best, T.int16(0), mask, op="lt")
            result = T.simd.vsel(T.simd.vxor(best, bits, mask), best, neg)
            T.simd.vsts(y[r], T.reinterpret(result, "float16x128"), one, "ONEPT_B16", extent=1)


def make(rows, cols, dtype, variant):
    if (rows, cols, dtype, variant) not in {
        (64, 32768, "bfloat16", "packed"),
        (64, 32768, "bfloat16", "overlap"),
        (128, 16384, "float16", "packed"),
    }:
        raise ValueError("unsupported short Amax route")

    if variant == "overlap":
        # Keep the 2x2 B strided store to isolate the two 64 KiB reads.
        @T.prim_func
        def main(X: T.Tensor((1, 64, 32768), dtype), Y: T.Tensor((64, 1), dtype)):
            with T.Kernel(32) as bx:
                x = T.alloc_shared((1, 1, 32768), dtype)
                y = T.alloc_shared((2, 16), dtype)
                T.annotate_buffer_versions({x: 2})
                for step in T.Pipelined(2, num_stages=2):
                    row = bx * 2 + step
                    T.copy(X[:, row : row + 1, :], x)
                    _wb_long(x, y, step, 1, False)
                T.copy(y[:, :1], Y[bx * 2 : bx * 2 + 2, :], l2_cache_ctrl=0)
        return main

    shape = (4, 128, 4096) if rows == 128 else (1, 64, 32768)
    batch = rows // 32

    @T.prim_func
    def packed(X: T.Tensor(shape, dtype), Y: T.Tensor((rows,), dtype)):
        with T.Kernel(32) as bx:
            y = T.alloc_shared((16,), dtype)
            row = bx * batch
            if rows == 64:
                x = T.alloc_shared((1, 2, 32768), dtype)
                T.copy(X[:, row : row + 2, :], x)
                _wb_long(x, y, 0, 2, True)
            else:
                plane = T.alloc_shared((1, 4, 4096), dtype)
                partial = T.alloc_shared((4, 4, 128), "int16")
                T.annotate_buffer_versions({plane: 2})
                for step in T.Pipelined(4, num_stages=2):
                    T.copy(X[step : step + 1, row : row + 4, :], plane)
                    _stream_segment(plane, partial, step, 4, 1, 4096, dtype)
                _wb_finish(partial, y)
            T.copy(y[:batch], Y[row : row + batch], l2_cache_ctrl=0)
    return packed


@lru_cache(maxsize=3)
def build(rows, cols, dtype, variant):
    kernel = tilelang.compile(make(rows, cols, dtype, variant), target="ascend", out_idx=[1])
    shape = (4, rows, cols // 4) if rows == 128 else (1, rows, cols)

    def call(x):
        return kernel(x.view(shape)).view(rows)

    return call
