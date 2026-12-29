"""OpenTileIR/Triton TopKMaskFwdOp via ordered-key threshold selection.

Rows with small or moderate k start from repeated top-value scans of the first
chunk (using an ordered bit-key mapping just for the sample), then update the
threshold key by Newton/linear-secant interpolation using the decoded float
value/exponent.  Full-row count passes and the final mask compare the original
logits directly against the threshold value decoded from the key, so no
full-row key workspace is written or read.  A full-range key bisection budget
guarantees the exact threshold when Newton stalls.  All chunk loads/stores are
unmasked; a partial last chunk overlaps the previous chunk and excludes overlap
lanes from counts with a register mask."""
import torch
import triton
import triton.language as tl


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
    if FMT == 0:
        raw16 = tl.where(neg, mag | 0x8000, mag)
        bits32 = raw16 << 16
        return tl.cast(bits32, tl.float32, bitcast=True)
    elif FMT == 1:
        expf = (mag >> 10) & 0x1F
        mant = mag & 0x3FF
        bits32 = ((expf + 112) << 23) | (mant << 13) | tl.where(neg, -2147483648, 0)
        return tl.cast(bits32, tl.float32, bitcast=True)
    else:
        bits32 = tl.where(neg, mag | -2147483648, mag)
        return tl.cast(bits32, tl.float32, bitcast=True)


@triton.jit
def _top_k_mask_kernel(
    raw_ptr, logits_ptr, k_ptr, out_ptr, V,
    BITS: tl.constexpr, CHUNK: tl.constexpr, FMT: tl.constexpr,
):
    row = tl.program_id(0)
    kk = tl.load(k_ptr + row)
    base = row.to(tl.int64) * V
    lane = tl.arange(0, CHUNK)
    n_chunks = tl.cdiv(V, CHUNK)
    last_start = V - CHUNK
    ninf = float("-inf")
    sentinel = -2147483647
    if kk >= V:
        for ci in tl.range(0, n_chunks):
            st = tl.minimum(ci * CHUNK, last_start)
            idx = st + lane
            vals = tl.load(logits_ptr + base + idx)
            tl.store(out_ptr + base + idx, vals)
    else:
        if kk <= 1:
            mx = tl.full((), sentinel, tl.int32)
            for ci in tl.range(0, n_chunks):
                st = tl.minimum(ci * CHUNK, last_start)
                ov = ci * CHUNK - st
                idx = st + lane
                raw = tl.load(raw_ptr + base + idx)
                key = _key_from_raw(raw, BITS)
                valid = lane >= ov
                key = tl.where(valid, key, sentinel)
                mx = tl.maximum(mx, tl.max(key, axis=0))
            mxv = _key_to_val(mx, BITS, FMT)
            for ci in tl.range(0, n_chunks):
                st = tl.minimum(ci * CHUNK, last_start)
                idx = st + lane
                vals = tl.load(logits_ptr + base + idx)
                keep = vals >= mxv
                tl.store(out_ptr + base + idx, tl.where(keep, vals, ninf))
        else:
            RMAX: tl.constexpr = 12
            r0 = (kk * CHUNK) // V
            sample_ok = r0 < RMAX
            p = tl.full((), 0, tl.int64)
            if sample_ok:
                cut = tl.full((), 2147483647, tl.int32)
                piv = tl.full((), sentinel, tl.int32)
                for r in tl.range(0, r0 + 1):
                    raw = tl.load(raw_ptr + base + lane)
                    key = _key_from_raw(raw, BITS)
                    key = tl.where(key < cut, key, sentinel)
                    best = tl.max(key, axis=0)
                    piv = tl.where(r == r0, best, piv)
                    cut = best
                p = piv.to(tl.int64)
            else:
                p = tl.full((), 0, tl.int64)
            INIT_LO: tl.constexpr = -(1 << (BITS - 1))
            INIT_HI: tl.constexpr = (1 << (BITS - 1))
            lo = tl.full((), INIT_LO, tl.int64)
            hi = tl.full((), INIT_HI, tl.int64)
            lc = tl.full((), 0.0, tl.float32)
            hc = tl.full((), 0.0, tl.float32)
            have_lo = tl.full((), 0, tl.int32)
            have_hi = tl.full((), 0, tl.int32)
            kkf = kk.to(tl.float32)
            for it in tl.range(0, 2 * BITS):
                if hi - lo > 1:
                    p32 = p.to(tl.int32)
                    pv = _key_to_val(p32, BITS, FMT)
                    cnt = tl.full((), 0.0, tl.float32)
                    for ci in tl.range(0, n_chunks):
                        st = tl.minimum(ci * CHUNK, last_start)
                        ov = ci * CHUNK - st
                        idx = st + lane
                        vals = tl.load(logits_ptr + base + idx)
                        valid = lane >= ov
                        cnt += tl.sum(tl.where(valid & (vals >= pv), 1.0, 0.0), axis=0)
                    if cnt >= kkf:
                        if p > lo:
                            lo = p
                            lc = cnt
                            have_lo = 1
                        elif p == lo:
                            lc = cnt
                    else:
                        if p < hi:
                            hi = p
                            hc = cnt
                            have_hi = 1
                        elif p == hi:
                            hc = cnt
                    if hi - lo > 1:
                        if sample_ok & (it < BITS) & (p32 > 0):
                            # Approximate normal-tail Newton step using the
                            # value and exponent decoded from the ordered key.
                            if FMT == 0:  # bfloat16
                                expf = (p32 >> 7) & 0xFF
                                ef = expf - 127
                                bits32 = p32 << 16
                                val = tl.cast(bits32, tl.float32, bitcast=True)
                                ksbits = (127 + 7 - ef) << 23
                                kscale = tl.cast(ksbits, tl.float32, bitcast=True)
                            elif FMT == 1:  # float16
                                expf = (p32 >> 10) & 0x1F
                                mantf = p32 & 0x3FF
                                ef = expf - 15
                                bits32 = ((expf + 112) << 23) | (mantf << 13)
                                val = tl.cast(bits32, tl.float32, bitcast=True)
                                ksbits = (127 + 10 - ef) << 23
                                kscale = tl.cast(ksbits, tl.float32, bitcast=True)
                            else:  # float32
                                expf = (p32 >> 23) & 0xFF
                                ef = expf - 127
                                val = tl.cast(p32, tl.float32, bitcast=True)
                                ksbits = (127 + 23 - ef) << 23
                                kscale = tl.cast(ksbits, tl.float32, bitcast=True)
                            cnt_safe = tl.maximum(cnt, 1.0)
                            slope = val + 1.0 / val
                            dk = ((cnt - kkf) / (cnt_safe * slope)) * kscale
                            d32 = dk.to(tl.int32)
                            d32 = tl.where(d32 == 0, tl.where(cnt > kkf, 1, -1), d32)
                            p = p + d32.to(tl.int64)
                        else:
                            if (have_lo != 0) & (have_hi != 0) & (sample_ok != 0):
                                den = tl.maximum(lc - hc, 1.0)
                                frac = (lc - kkf) / den
                                span = (hi - lo).to(tl.float32)
                                p = lo + (frac * span).to(tl.int64)
                            else:
                                p = lo + (hi - lo) // 2
                        p = tl.maximum(p, lo + 1)
                        p = tl.minimum(p, hi - 1)
            lo32 = lo.to(tl.int32)
            lov = _key_to_val(lo32, BITS, FMT)
            for ci in tl.range(0, n_chunks):
                st = tl.minimum(ci * CHUNK, last_start)
                idx = st + lane
                vals = tl.load(logits_ptr + base + idx)
                keep = vals >= lov
                tl.store(out_ptr + base + idx, tl.where(keep, vals, ninf))

def top_k_mask(logits, k, out=None, **kwargs):
    logits = logits.contiguous()
    k = k.to(torch.int32).contiguous().view(-1)
    B, V = logits.shape
    if out is None:
        out = torch.empty_like(logits)
    if logits.dtype in (torch.bfloat16, torch.float16):
        raw = logits.view(torch.int16)
        bits = 16
    elif logits.dtype == torch.float32:
        raw = logits.view(torch.int32)
        bits = 32
    else:
        raise TypeError(f"unsupported dtype {logits.dtype}")
    chunk = 16384
    while chunk > V and chunk > 128:
        chunk //= 2
    if logits.dtype == torch.bfloat16:
        fmt = 0
    elif logits.dtype == torch.float16:
        fmt = 1
    else:
        fmt = 2
    _top_k_mask_kernel[(B,)](
        raw, logits, k, out, V, bits, chunk, fmt, num_warps=4,
    )
    return out
