"""R42 traffic diagnostics only. These checksums are not Amax results.

Both probes retain the full GM transfers and output slices. 'traffic' loads
the first and last 128 lanes of each row in each plane from UB. 'scan' XORs
all UB vectors instead. A signed horizontal maximum consumes all 128 lanes,
then a bit mask keeps the result finite for both floating-point formats.
"""

from functools import lru_cache

import tilelang
import tilelang.ascend.language as T


@T.macro
def _checksum(x, out, step, batch: int, width: int, dtype: str, scan: bool, direct: bool):
    with T.SimdVF():
        mask = T.simd.pset(16)
        one = T.simd.pset(16, "PAT_VL1")
        finite = T.simd.vdup(T.int16(16383), "int16")
        for r in T.serial(batch):
            if scan:
                accum = T.simd.alloc_local(4, "int16")
                for j in T.unroll(4):
                    accum[j] = T.simd.vdup(T.int16(0), "int16")
                for i in T.serial(width // 512):
                    for j in T.unroll(4):
                        raw = T.simd.vld(x[0, r, i * 512 + j * 128])
                        accum[j] = T.simd.vxor(accum[j], T.reinterpret(raw, "int16x128"), mask)
                a = T.simd.vxor(accum[0], accum[1], mask)
                b = T.simd.vxor(accum[2], accum[3], mask)
            else:
                a = T.reinterpret(T.simd.vld(x[0, r, 0]), "int16x128")
                b = T.reinterpret(T.simd.vld(x[0, r, width - 128]), "int16x128")
            folded = T.simd.vxor(a, b, mask)
            if direct:
                result = T.simd.vand(T.simd.vcmax(folded, mask), finite, mask)
                T.simd.vsts(out[r, 0], T.reinterpret(result, dtype + "x128"), one, extent=1)
            else:
                T.simd.vsts(out[step, r, 0], folded, mask)


def make(rows, cols, dtype, variant):
    if (rows, cols, dtype) not in {(64, 32768, "bfloat16"), (128, 16384, "float16")}:
        raise ValueError("unsupported R42 case")
    scan = {"traffic": False, "scan": True}[variant]
    batch = rows // 32
    planes = 4 if rows == 128 else 1
    width = cols // planes

    @T.prim_func
    def main(X: T.Tensor((planes, rows, width), dtype), Y: T.Tensor((rows, 1), dtype)):
        with T.Kernel(32) as bx:
            x = T.alloc_shared((1, batch, width), dtype)
            y = T.alloc_shared((batch, 16), dtype)
            row = bx * batch
            if planes == 1:
                T.copy(X[:, row : row + batch, :], x)
                _checksum(x, y, 0, batch, width, dtype, scan, True)
            else:
                partial = T.alloc_shared((4, batch, 128), "int16")
                T.annotate_buffer_versions({x: 2})
                for step in T.Pipelined(4, num_stages=2):
                    T.copy(X[step : step + 1, row : row + batch, :], x)
                    _checksum(x, partial, step, batch, width, dtype, scan, False)
                with T.SimdVF():
                    mask = T.simd.pset(16)
                    one = T.simd.pset(16, "PAT_VL1")
                    finite = T.simd.vdup(T.int16(16383), "int16")
                    for r in T.serial(batch):
                        a = T.simd.vxor(T.simd.vld(partial[0, r, 0]), T.simd.vld(partial[1, r, 0]), mask)
                        b = T.simd.vxor(T.simd.vld(partial[2, r, 0]), T.simd.vld(partial[3, r, 0]), mask)
                        folded = T.simd.vxor(a, b, mask)
                        result = T.simd.vand(T.simd.vcmax(folded, mask), finite, mask)
                        T.simd.vsts(y[r, 0], T.reinterpret(result, dtype + "x128"), one, extent=1)
            T.copy(y[:, :1], Y[row : row + batch, :], l2_cache_ctrl=0)

    return main


@lru_cache(maxsize=4)
def build(rows, cols, dtype, variant):
    kernel = tilelang.compile(make(rows, cols, dtype, variant), target="ascend", out_idx=[1])
    planes = 4 if rows == 128 else 1

    def call(x):
        return kernel(x.view(planes, rows, cols // planes)).view(rows)

    return call


def reference(x, variant="traffic"):
    import numpy as np
    import torch

    rows, width = x.shape[-2:]
    bits = x.detach().cpu().contiguous().view(torch.int16).numpy().reshape(-1, rows, width // 128, 128)
    if variant == "traffic":
        bits = bits[:, :, (0, -1), :]
    elif variant != "scan":
        raise ValueError(variant)
    folded = np.bitwise_xor.reduce(bits, axis=(0, 2))
    return torch.from_numpy(folded.max(axis=1) & 16383).view(x.dtype)
