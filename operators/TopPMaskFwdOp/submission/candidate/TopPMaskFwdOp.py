"""OpenTileIR/Triton TopPMaskFwdOp: per-row ordered-key threshold selection.

The kernel scans each row in unmasked overlapping chunks.  It maps the input
dtype's bit pattern to a monotonic integer key, computes the float32 softmax
normaliser from the row maximum, then bisects the key range for the smallest
cut whose strictly-greater weight is below p * Z.  The final pass writes back
the original raw bits or the raw -inf bits, so retained logits are bit-exact.
Special rows (NaN or non-finite maximum) copy the input unchanged.
"""
import argparse
import torch
import triton
import triton.language as tl
import torch_npu  # noqa: F401 -- registers torch.npu


@triton.jit
def _key_from_raw(raw, BITS: tl.constexpr):
    if BITS == 16:
        bits = raw.to(tl.int32) & 0xFFFF
        mag = bits & 0x7FFF
        neg = (bits & 0x8000) != 0
        return tl.where(neg, -mag, mag)
    else:
        bits = raw.to(tl.int32)
        mag = bits & 0x7FFFFFFF
        neg = bits < 0
        return tl.where(neg, -mag, mag)


@triton.jit
def _key_to_val(k, BITS: tl.constexpr, FMT: tl.constexpr):
    neg = k < 0
    mag = tl.where(neg, -k, k)
    if FMT == 0:  # bfloat16 bits in high half of float32
        raw16 = tl.where(neg, mag | 0x8000, mag)
        bits32 = raw16 << 16
        return tl.cast(bits32, tl.float32, bitcast=True)
    elif FMT == 1:  # float16
        expf = (mag >> 10) & 0x1F
        mant = mag & 0x3FF
        bits32 = ((expf + 112) << 23) | (mant << 13) | tl.where(neg, -2147483648, 0)
        val = tl.cast(bits32, tl.float32, bitcast=True)
        sub = mant.to(tl.float32) * 5.960464477539063e-08
        sub = tl.where(neg, -sub, sub)
        return tl.where(expf == 0, sub, val)
    else:  # float32
        bits32 = tl.where(neg, mag | -2147483648, mag)
        return tl.cast(bits32, tl.float32, bitcast=True)


@triton.jit
def _top_p_mask_kernel(
    x_ptr,
    out_ptr,
    p_ptr,
    V,
    BITS: tl.constexpr,
    FMT: tl.constexpr,
    CHUNK: tl.constexpr,
):
    row = tl.program_id(0)
    base = row.to(tl.int64) * V
    pval = tl.load(p_ptr + row)
    lane = tl.arange(0, CHUNK)
    n_chunks = tl.cdiv(V, CHUNK)
    last_start = V - CHUNK
    ninf = -float("inf")
    INF = float("inf")

    row_max = tl.full((), ninf, tl.float32)
    has_nan = tl.full((), 0, tl.int32)
    for ci in tl.range(0, n_chunks):
        st = tl.minimum(ci * CHUNK, last_start)
        ov = ci * CHUNK - st
        idx = st + lane
        valid = lane >= ov
        vals = tl.load(x_ptr + base + idx)
        vf = vals.to(tl.float32)
        row_max = tl.maximum(row_max, tl.max(tl.where(valid, vf, ninf), axis=0))
        nan_here = tl.where(valid & (vf != vf), 1, 0)
        has_nan = tl.maximum(has_nan, tl.max(nan_here, axis=0))

    special = (has_nan != 0) | (row_max == INF) | (row_max == -INF)
    if special:
        for ci in tl.range(0, n_chunks):
            st = tl.minimum(ci * CHUNK, last_start)
            idx = st + lane
            vals = tl.load(x_ptr + base + idx)
            tl.store(out_ptr + base + idx, vals)
    elif pval <= 0.0:
        for ci in tl.range(0, n_chunks):
            st = tl.minimum(ci * CHUNK, last_start)
            idx = st + lane
            tl.store(out_ptr + base + idx, tl.full((CHUNK,), ninf, tl.float32).to(x_ptr.dtype.element_ty))
    else:
        Z = tl.full((), 0.0, tl.float32)
        for ci in tl.range(0, n_chunks):
            st = tl.minimum(ci * CHUNK, last_start)
            ov = ci * CHUNK - st
            idx = st + lane
            valid = lane >= ov
            vals = tl.load(x_ptr + base + idx)
            w = tl.exp(vals.to(tl.float32) - row_max)
            Z += tl.sum(tl.where(valid, w, 0.0), axis=0)
        target = pval * Z

        lo = tl.full((), -(1 << (BITS - 1)), tl.int64)
        hi = tl.full((), 1 << (BITS - 1), tl.int64)
        for _it in tl.range(0, BITS):
            if hi - lo > 1:
                mid = (lo + hi) // 2
                mid32 = mid.to(tl.int32)
                midv = _key_to_val(mid32, BITS, FMT)
                mass = tl.full((), 0.0, tl.float32)
                for ci in tl.range(0, n_chunks):
                    st = tl.minimum(ci * CHUNK, last_start)
                    ov = ci * CHUNK - st
                    idx = st + lane
                    valid = lane >= ov
                    vals = tl.load(x_ptr + base + idx)
                    vf = vals.to(tl.float32)
                    w = tl.exp(vf - row_max)
                    gt = valid & (vf > midv)
                    mass += tl.sum(tl.where(gt, w, 0.0), axis=0)
                if mass < target:
                    hi = mid
                else:
                    lo = mid

        cutv = _key_to_val(hi.to(tl.int32), BITS, FMT)
        for ci in tl.range(0, n_chunks):
            st = tl.minimum(ci * CHUNK, last_start)
            idx = st + lane
            vals = tl.load(x_ptr + base + idx)
            keep = vals.to(tl.float32) >= cutv
            tl.store(out_ptr + base + idx, tl.where(keep, vals, ninf))

def top_p_mask(logits: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    """Mask every logit whose strictly-more-probable mass already reaches p."""
    logits = logits.contiguous()
    p = p.to(dtype=torch.float32, device=logits.device).contiguous().reshape(-1)
    B, V = logits.shape
    out = torch.empty_like(logits)
    if logits.dtype == torch.bfloat16:
        bits, fmt = 16, 0
    elif logits.dtype == torch.float16:
        bits, fmt = 16, 1
    elif logits.dtype == torch.float32:
        bits, fmt = 32, 2
    else:
        raise TypeError(f"unsupported dtype {logits.dtype}")
    chunk_cap = 4096
    limit = V if V < chunk_cap else chunk_cap
    chunk = 1 << (limit.bit_length() - 1)
    _top_p_mask_kernel[(B,)](
        logits,
        out,
        p,
        V,
        BITS=bits,
        FMT=fmt,
        CHUNK=chunk,
        num_warps=4,
    )
    return out

def golden_top_p_mask(logits: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    """Independent PyTorch CPU reference for the top-p mask contract."""
    x = logits.detach().to(device="cpu")
    pv = p.detach().to(device="cpu", dtype=torch.float32).reshape(-1)
    probs = x.float().softmax(-1)
    ordered, order = probs.sort(-1, descending=True)
    exclusive = ordered.cumsum(-1) - ordered
    first = torch.searchsorted(-ordered, -ordered, side="left").clamp(
        max=probs.shape[-1] - 1
    )
    above = torch.empty_like(probs).scatter(
        -1, order, exclusive.gather(-1, first)
    )
    return x.masked_fill(above >= pv.view(-1, 1), float("-inf"))


def _check_case(B, V, dtype, p_mode="normal", seed=0):
    dev = torch.device("npu")
    torch.manual_seed(seed)
    if dtype == torch.float16:
        logits = (torch.randn(B, V, dtype=torch.float32) * 2.0).to(dtype).to(dev)
    elif dtype == torch.bfloat16:
        logits = (torch.randn(B, V, dtype=torch.float32) * 2.0).to(dtype).to(dev)
    else:
        logits = (torch.randn(B, V, dtype=torch.float32) * 2.0).to(dtype).to(dev)
    if p_mode == "zero":
        p = torch.zeros(B, dtype=torch.float32, device=dev)
    elif p_mode == "one":
        p = torch.ones(B, dtype=torch.float32, device=dev)
    else:
        p = (torch.rand(B, dtype=torch.float32, device=dev) * 0.45 + 0.5)
        p[0] = 1.0
    out = top_p_mask(logits, p)
    ref = golden_top_p_mask(logits, p).to(device=dev)
    if p_mode == "zero":
        assert (out == float("-inf")).all()
    if p_mode == "one":
        probs = logits.float().softmax(-1)
        assert torch.equal(out != float("-inf"), probs > 0)
    kept = out != float("-inf")
    ref_kept = ref != float("-inf")
    probs = logits.float().softmax(-1)
    ordered, order = probs.sort(-1, descending=True)
    exclusive = ordered.cumsum(-1) - ordered
    first = torch.searchsorted(-ordered, -ordered, side="left").clamp(max=V - 1)
    above = torch.empty_like(probs).scatter(
        -1, order, exclusive.gather(-1, first)
    )
    near = (above - p.view(-1, 1)).abs() <= 1e-4
    assert not ((kept ^ ref_kept) & ~near).any()
    finite = kept & torch.isfinite(ref)
    assert torch.equal(out[finite].view(torch.int16 if dtype != torch.float32 else torch.int32),
                       logits[finite].view(torch.int16 if dtype != torch.float32 else torch.int32))


def run_L0():
    for dtype in (torch.bfloat16, torch.float16, torch.float32):
        for mode in ("normal", "zero", "one"):
            _check_case(2, 128, dtype, p_mode=mode, seed=1)
            _check_case(2, 257, dtype, p_mode=mode, seed=2)


def run_L1():
    for dtype in (torch.bfloat16, torch.float16, torch.float32):
        _check_case(4, 4096, dtype, p_mode="normal", seed=3)
        _check_case(17, 32000, dtype, p_mode="normal", seed=4)


def run_L2():
    _check_case(64, 128256, torch.bfloat16, p_mode="normal", seed=5)


def run_boundary():
    dev = torch.device("npu")
    B, V = 4, 4096
    logits = torch.randn(B, V, dtype=torch.float32, device=dev)
    logits[0, :3] = 0.0
    logits[1, 0] = float("nan")
    logits[2, 0] = float("inf")
    logits[3] = float("-inf")
    p = torch.tensor([0.5, 0.5, 0.5, 0.5], dtype=torch.float32, device=dev)
    out = top_p_mask(logits, p)
    ref = golden_top_p_mask(logits, p).to(dev)
    assert torch.equal(out[1:].isnan(), ref[1:].isnan())
    assert torch.equal(out[2:] != float("-inf"), ref[2:] != float("-inf"))
    assert torch.equal(out[3] != float("-inf"), ref[3] != float("-inf"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--level", choices=["L0", "L1", "L2", "boundary", "all"], default="L0")
    args = parser.parse_args()
    table = {"L0": run_L0, "L1": run_L1, "L2": run_L2, "boundary": run_boundary}
    if args.level == "all":
        for fn in table.values():
            fn()
    else:
        table[args.level]()
    print("[PRECISION_PASS]")
