"""Triton/OpenTile implementation for the five contiguous AmaxFwdOp workloads."""

import torch
import triton
import triton.language as tl


@triton.jit
def _maxprop(x, y):
    return tl.maximum(x, y, propagate_nan=tl.PropagateNan.ALL)


@tl.core.builtin
def _pair(x, y, _semantic=None):
    # tl.maximum promotes BF16 inputs. Keep equal-width pairs native until
    # the last horizontal reduction, where the backend needs an FP32 carrier.
    return _semantic.maximum(x, y, tl.PropagateNan.ALL)


@triton.jit
def _amax(X, Y, PLANES: tl.constexpr, ROWS: tl.constexpr, COLS: tl.constexpr,
          BLOCK: tl.constexpr):
    GROUP: tl.constexpr = (8 if X.dtype.element_ty == tl.float16 else 4) if PLANES == 1 and COLS == 4096 else 2
    strips: tl.constexpr = (COLS + BLOCK - 1) // BLOCK
    dtype: tl.constexpr = tl.float32 if X.dtype.element_ty == tl.bfloat16 else X.dtype.element_ty
    if ROWS == 64:
        # Four two-row transfers. Each program owns both complete results.
        dst = tl.program_id(0) * 2 + tl.arange(0, 2)
        ptr = X + dst[:, None] * COLS + tl.arange(0, 8192)[None, :]
        left = _pair(tl.load(ptr), tl.load(ptr + 8192))
        right = _pair(tl.load(ptr + 16384), tl.load(ptr + 24576))
        peaks = _pair(left, right).to(tl.float32)
        tl.store(Y + dst, tl.reduce(peaks, 1, _maxprop))
    elif ROWS == 128:
        dst = tl.program_id(0) * 4 + tl.arange(0, 4)
        ptr = X + dst[:, None] * COLS + tl.arange(0, BLOCK)[None, :]
        p0 = _maxprop(tl.load(ptr), tl.load(ptr + ROWS * COLS))
        p1 = _maxprop(tl.load(ptr + 2 * ROWS * COLS), tl.load(ptr + 3 * ROWS * COLS))
        tl.store(Y + dst, tl.reduce(_maxprop(p0, p1), 1, _maxprop))
    else:
        for pid in range(tl.program_id(0), ROWS // GROUP, 56):
            rows = pid * GROUP + tl.arange(0, GROUP)
            first = X + rows[:, None] * COLS + tl.arange(0, BLOCK)[None, :]
            peaks = tl.load(first).to(dtype)
            if PLANES * strips > 1:
                for part in tl.static_range(1, PLANES * strips):
                    plane = part // strips
                    start = (part % strips) * BLOCK
                    if start + BLOCK > COLS:
                        start = COLS - BLOCK
                    x = tl.load(first + (plane * ROWS * COLS + start)).to(dtype)
                    peaks = _maxprop(peaks, x)
            tl.store(Y + rows, tl.reduce(peaks, 1, _maxprop))


class AmaxFwdOp:
    def __init__(self, dim=-1, keepdim=False):
        self.dim = tuple(dim) if isinstance(dim, list) else dim
        self.keepdim = keepdim

    def __call__(self, x, *, out=None):
        if (x.device.type != "npu" or not x.is_contiguous() or self.keepdim
                or x.dtype not in (torch.float16, torch.bfloat16, torch.float32)):
            raise ValueError("expected a contiguous floating NPU input, keepdim=False")
        if x.ndim == 2 and self.dim == -1:
            planes, rows, cols = 1, *x.shape
        elif x.ndim == 3 and self.dim == (0, 2):
            planes, rows, cols = x.shape
        else:
            raise ValueError("expected 2D dim=-1 or 3D dim=(0,2)")
        if (planes,rows,cols) not in ((1,64,32768),(4,128,4096),(1,2048,4096),(1,2048,11008)):
            raise ValueError("expected a project Amax shape")
        if out is None:
            # Split small output writers across a 512-byte boundary.
            if rows <= 128:
                begin = 256 - rows // 2
                out = x.new_empty(begin+rows)[begin:]
            else:
                out = x.new_empty(rows)
        elif (out.shape != (rows,) or not out.is_contiguous() or out.dtype != x.dtype
              or out.device != x.device):
            raise ValueError("invalid output tensor")
        block = 4096 if cols % 4096 == 0 else (2048 if cols >= 2048 else 256)
        self.compiled = _amax[(32 if rows <= 128 else 56,)](
            x, out, planes, rows, cols, block, autoblockify=False, enable_buffer_mutex_sync=rows > 128)
        return out
