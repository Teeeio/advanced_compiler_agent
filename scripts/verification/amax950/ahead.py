"""Amax on A5. Issue the entire block's reads before the first vector wait."""
from functools import lru_cache

import tilelang
import tilelang.ascend.language as T
from stream import _stream_finish, _stream_segment
from writeback import _wb_long


def ahead_config():
    # The post_permute SIMD path uses the same explicit event and storage policy.
    return {
        tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: False,
        tilelang.PassConfigKey.TL_DISABLE_SHARED_MEMORY_REUSE: True,
        tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
    }


def make(rows, cols, dtype, variant):
    if rows == 64 and variant == "ahead":
        @T.prim_func
        def long_rows(X: T.Tensor((1, 64, 32768), dtype), Y: T.Tensor((64, 1), dtype)):
            with T.Kernel(32) as bx:
                x0 = T.alloc_shared((1, 1, 32768), dtype)
                x1 = T.alloc_shared((1, 1, 32768), dtype)
                y = T.alloc_shared((2, 16), dtype)
                r = bx * 2
                T.copy(X[:, r : r + 1, :], x0)
                T.ascend_set_flag("MTE2_V", 0)
                T.copy(X[:, r + 1 : r + 2, :], x1)
                T.ascend_set_flag("MTE2_V", 1)
                T.ascend_wait_flag("MTE2_V", 0)
                _wb_long(x0, y, 0, 1, False)
                T.ascend_wait_flag("MTE2_V", 1)
                _wb_long(x1, y, 1, 1, False)
                T.ascend_set_flag("V_MTE3", 0)
                T.ascend_wait_flag("V_MTE3", 0)
                T.copy(y[:, :1], Y[r : r + 2, :], l2_cache_ctrl=0)
        return long_rows

    # The long-row split stores two halves per row in adjacent scratch slots.
    # The 3D reduction stores four planes per output group in the same order.
    groups = 2 if rows == 64 else 1
    batch = 1 if rows == 64 else (4 if variant == "ahead" else 2)
    width = 16384 if rows == 64 else 4096
    shape = (1, 64, 32768) if rows == 64 else (4, 128, 4096)
    count = groups * batch

    @T.prim_func
    def four_reads(X: T.Tensor(shape, dtype), Y: T.Tensor((rows, 1), dtype)):
        with T.Kernel(rows // count) as bx:
            x0 = T.alloc_shared((1, batch, width), dtype)
            x1 = T.alloc_shared((1, batch, width), dtype)
            x2 = T.alloc_shared((1, batch, width), dtype)
            x3 = T.alloc_shared((1, batch, width), dtype)
            partial = T.alloc_shared((4, batch, 128), "int16")
            y = T.alloc_shared((count, 16), dtype)
            r = bx * count
            if rows == 64:
                T.copy(X[:, r : r + 1, :width], x0)
                T.ascend_set_flag("MTE2_V", 0)
                T.copy(X[:, r : r + 1, width:], x1)
                T.ascend_set_flag("MTE2_V", 1)
                T.copy(X[:, r + 1 : r + 2, :width], x2)
                T.ascend_set_flag("MTE2_V", 2)
                T.copy(X[:, r + 1 : r + 2, width:], x3)
            else:
                T.copy(X[0:1, r : r + batch, :], x0)
                T.ascend_set_flag("MTE2_V", 0)
                T.copy(X[1:2, r : r + batch, :], x1)
                T.ascend_set_flag("MTE2_V", 1)
                T.copy(X[2:3, r : r + batch, :], x2)
                T.ascend_set_flag("MTE2_V", 2)
                T.copy(X[3:4, r : r + batch, :], x3)
            T.ascend_set_flag("MTE2_V", 3)
            T.ascend_wait_flag("MTE2_V", 0)
            _stream_segment(x0, partial, 0, batch, 1, width, dtype)
            T.ascend_wait_flag("MTE2_V", 1)
            _stream_segment(x1, partial, 1, batch, 1, width, dtype)
            T.ascend_wait_flag("MTE2_V", 2)
            _stream_segment(x2, partial, 2, batch, 1, width, dtype)
            T.ascend_wait_flag("MTE2_V", 3)
            _stream_segment(x3, partial, 3, batch, 1, width, dtype)
            _stream_finish(partial, y, groups, batch, 4 // groups, dtype)
            T.ascend_set_flag("V_MTE3", 0)
            T.ascend_wait_flag("V_MTE3", 0)
            T.copy(y[:, :1], Y[r : r + count, :], l2_cache_ctrl=0)
    return four_reads


@lru_cache(maxsize=4)
def build(rows, cols, dtype, variant):
    kernel = tilelang.compile(make(rows, cols, dtype, variant), target="ascend",
                              out_idx=[1], pass_configs=ahead_config())
    shape = (4, rows, 4096) if rows == 128 else (1, rows, cols)

    def call(x):
        return kernel(x.view(shape)).view(rows)

    return call
