"""Fused per-token E4M3FN quantization for the five OpenTile 950PR workloads."""
import torch
import triton
import triton.language as tl


@triton.jit
def _fp8_group(X, S, Q, H: tl.constexpr, D: tl.constexpr, RECIP: tl.constexpr, SOFT: tl.constexpr):
    rows = tl.program_id(0) * H + tl.arange(0, H)
    off = rows[:, None] * D + tl.arange(0, D)[None, :]
    x = tl.load(X + off).to(tl.float32)
    peak = tl.maximum(tl.max(tl.abs(x), axis=1), 1.e-4)
    scale = peak / 448.
    if RECIP:
        norm = x * (448. / peak)[:, None]
    else:
        norm = x / scale[:, None]
    clipped = tl.maximum(-448., tl.minimum(norm, 448.))
    if SOFT:
        # E4M3 subnormals have spacing 2^-9, the FP32 spacing at 2^14.
        # Round normals before removing the FP32 exponent bias to keep carries.
        magnitude = tl.abs(clipped)
        bits = magnitude.to(tl.int32, bitcast=True)
        sign = (clipped.to(tl.int32, bitcast=True) >> 24) & 128
        unbias = ((bits + 0x7ffff + ((bits >> 20) & 1)) >> 20) - 960
        subnormal = (magnitude + 16384.).to(tl.int32, bitcast=True) - 0x46800000
        fp8 = (sign | tl.where(magnitude < 0.015625, subnormal, unbias)).to(tl.uint8)
    else:
        fp8 = clipped.to(tl.float8e4nv, fp_downcast_rounding="rtne")
    tl.store(S + rows, scale)
    tl.store(Q + off, fp8)


@triton.jit
def _fp8_group_2d(X, S, Q, H: tl.constexpr, D: tl.constexpr, LOW: tl.constexpr,
                    FAST: tl.constexpr, DIRECT: tl.constexpr, CHECK: tl.constexpr):
    rows = tl.program_id(0) * H + tl.arange(0, H)
    off = rows[:, None] * D + tl.arange(0, D)[None, :]
    raw = tl.load(X + off)
    x = raw.to(tl.float32)
    if LOW:
        p = tl.max(tl.abs(raw), axis=1).to(tl.float32)
    else:
        p = tl.max(tl.abs(x), axis=1)
    peak = tl.maximum(p, 1.e-4)
    if FAST:
        scale = peak * (1.0 / 448.)
    else:
        scale = peak / 448.
    if DIRECT:
        y = x / scale[:, None]
    else:
        y = x * (448. / peak)[:, None]
    if not FAST:
        y = tl.maximum(-448., tl.minimum(y, 448.))
    # For finite inputs |x| <= peak. FP32 roundoff near 448 is below
    # half a step of E4M3FN. CHECK exposes the pre-cast values only on CPU.
    if CHECK:
        out = y
    else:
        out = y.to(tl.float8e4nv, fp_downcast_rounding="rtne")
    tl.store(S + rows, scale)
    tl.store(Q + off, out)


# tile, reduce input directly, fold scale and omit redundant clip, divide by scale
MODES = {
    "short": (2048, False, False, False),
    "fold": (4096, False, True, False),
    "lean": (2048, False, True, False),
    "low": (2048, True, True, False),
    "tiny": (1024, False, True, False),
    "quotient": (4096, False, True, True),
    "ratio": (2048, False, True, True),
}


class FP8QuantFwdOp:
    def __init__(self, tile=4096, reciprocal=True, software=False, mode=None):
        self.tile = tile
        self.reciprocal = reciprocal
        self.software = software
        self.mode = mode

    def __call__(self, input_tensor):
        x = input_tensor
        if (x.ndim != 4 or x.shape[-1] not in (64, 128) or not x.is_contiguous()
                or x.dtype not in (torch.float16, torch.bfloat16, torch.float32)
                or self.tile not in (1024, 2048, 4096, 8192) or x.numel() % self.tile):
            raise ValueError("requires complete tiles of contiguous 64- or 128-wide token groups")
        scale = x.new_empty(x.shape[:-1], dtype=torch.float32)
        encoded = x.new_empty(x.shape, dtype=torch.uint8 if self.software else torch.float8_e4m3fn)
        width = x.shape[-1]
        if self.mode:
            tile, low, fast, direct = MODES[self.mode]
            self.compiled = _fp8_group_2d[(x.numel() // tile,)](
                x, scale, encoded, tile // width, width, low, fast, direct, False)
        else:
            self.compiled = _fp8_group[(x.numel() // self.tile,)](
                x, scale, encoded, self.tile // width, width, self.reciprocal, self.software
            )
        return scale, encoded.view(torch.float8_e4m3fn) if self.software else encoded
