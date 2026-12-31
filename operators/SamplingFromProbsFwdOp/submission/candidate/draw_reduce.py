"""SIMD residual weights and chunk totals for categorical draws."""

import tilelang.ascend.language as T


@T.macro
def _weights_tile(x, d, out, count, residual: bool):
    with T.SimdVF():
        mask = T.simd.pset(32)
        one = T.simd.pset(32, "PAT_VL1")
        total = T.simd.alloc_local(1, "float32")
        total[0] = T.simd.vdup(T.float32(0), "float32")
        zero = T.simd.vdup(T.float32(0), "float32")
        for j in T.serial((count + 63) // 64):
            valid = T.simd.update_mask(T.min(64, count - j * 64), 32)
            weight = T.simd.vld(x[j * 64])
            if residual:
                weight = T.simd.vmax(T.simd.vsub(weight, T.simd.vld(d[j * 64]), mask), zero, mask)
            weight = T.simd.vsel(weight, zero, valid)
            total[0] = T.simd.vadd(total[0], weight, mask)
        result = T.simd.vcadd(total[0], mask)
        T.simd.vsts(out[0], result, one, extent=1)


@T.macro
def _sum_pair(x, out, c0, c1):
    """Totals of two adjacent 8192-wide chunks sharing one 16384-wide buffer.

    The two accumulator chains are independent, so one chain's ``vload`` /
    ``vadd`` latency hides behind the other's.  Together with the wider job and
    the third pipeline stage this lifted ``parts`` from ~2.5 to ~3.6 TB/s
    (1.44x on B=256).  The totals leave through one ``vst2`` (``out[0]`` =
    chunk 0, ``out[1]`` = chunk 1); two scalar ``vsts(..., extent=1)`` in one
    frame is the known 507035 aivec fault.
    """
    chunk = 8192
    with T.SimdVF():
        mask = T.simd.pset(32)
        zero = T.simd.vdup(T.float32(0), "float32")
        acc0 = T.simd.alloc_local(1, "float32")
        acc1 = T.simd.alloc_local(1, "float32")
        acc0[0] = zero
        acc1[0] = zero
        full0 = c0 // 64
        for j in T.serial(full0):
            acc0[0] = T.simd.vadd(acc0[0], T.simd.vld(x[j * 64]), mask)
        if c0 > full0 * 64:
            valid0 = T.simd.update_mask(c0 - full0 * 64, 32)
            tail0 = T.simd.vsel(T.simd.vld(x[full0 * 64]), zero, valid0)
            acc0[0] = T.simd.vadd(acc0[0], tail0, mask)
        full1 = c1 // 64
        for j in T.serial(full1):
            acc1[0] = T.simd.vadd(acc1[0], T.simd.vld(x[chunk + j * 64]), mask)
        if c1 > full1 * 64:
            valid1 = T.simd.update_mask(c1 - full1 * 64, 32)
            tail1 = T.simd.vsel(T.simd.vld(x[chunk + full1 * 64]), zero, valid1)
            acc1[0] = T.simd.vadd(acc1[0], tail1, mask)
        # tilelang 0.1.15 has no vst2: assemble lane0=total0, lane1=total1 into one
        # vector and issue a single vector store (the caller only reads out[0:2]).
        lanes = T.simd.vci(T.int32(0), "int32")
        zero_index = T.simd.vdup(T.int32(0), "int32")
        total0 = T.simd.vcadd(acc0[0], mask)
        total1 = T.simd.vcadd(acc1[0], mask)
        broadcast0 = T.simd.vselr(total0, zero_index)
        broadcast1 = T.simd.vselr(total1, zero_index)
        lane1 = T.simd.vcmps(lanes, 1, mask, op="eq")
        pair = T.simd.vsel(broadcast1, broadcast0, lane1)
        T.simd.vsts(out[0], pair, mask)


@T.macro
def _chunk_sub(x, base, c, acc, pack, zero, lanes, zeros_idx, mask):
    """One chunk: exact lane-wise total in ``acc`` plus 512-lane sums in ``pack``.

    ``acc`` runs over the same vectors in the same order as ``_sum_pair`` so
    the chunk total is bitwise unchanged.  ``pack[0..15]`` collects the sums
    of the chunk's 512-element sub-blocks; the select step uses them to scan
    only the chosen 512 elements instead of the full 8192-wide chunk.
    """
    fs = c // 512
    rem = c - fs * 512
    sub = T.simd.alloc_local(1, "float32")
    sub_t = T.simd.alloc_local(1, "float32")
    for s in T.serial(fs):
        sub[0] = zero
        for jj in T.serial(8):
            v = T.simd.vld(x[base + s * 512 + jj * 64])
            acc[0] = T.simd.vadd(acc[0], v, mask)
            sub[0] = T.simd.vadd(sub[0], v, mask)
        r = T.simd.vcadd(sub[0], mask)
        b = T.simd.vselr(r, zeros_idx)
        mk = T.simd.vcmps(lanes, s, mask, op="eq")
        pack[0] = T.simd.vsel(b, pack[0], mk)
    sub_t[0] = zero
    for jj in T.serial((rem + 63) // 64):
        valid = T.simd.update_mask(T.min(64, rem - jj * 64), 32)
        v = T.simd.vsel(T.simd.vld(x[base + fs * 512 + jj * 64]), zero, valid)
        acc[0] = T.simd.vadd(acc[0], v, mask)
        sub_t[0] = T.simd.vadd(sub_t[0], v, mask)
    rt = T.simd.vcadd(sub_t[0], mask)
    bt = T.simd.vselr(rt, zeros_idx)
    mkt = T.simd.vcmps(lanes, fs, mask, op="eq")
    pack[0] = T.simd.vsel(bt, pack[0], mkt)


@T.macro
def _sum_pair_to(x, dest, off, c0, c1):
    """Two chunks: totals and 512-lane sub-sums into ``dest[off..off+128]``.

    Layout: chunk 0 pack at ``dest[off..off+64)``, chunk 1 pack at
    ``dest[off+64..off+128)``.  Each 64-lane pack holds 512-lane sub-sums in
    lanes 0..15 and the exact chunk total in lane 16.  The fused kernel keeps
    these slots in shared memory so one block can draw its own rows without a
    second launch or a global-memory round trip.
    """
    chunk = 8192
    with T.SimdVF():
        mask = T.simd.pset(32)
        zero = T.simd.vdup(T.float32(0), "float32")
        lanes = T.simd.vci(T.int32(0), "int32")
        zeros_idx = T.simd.vdup(T.int32(0), "int32")
        acc0 = T.simd.alloc_local(1, "float32")
        acc1 = T.simd.alloc_local(1, "float32")
        pack0 = T.simd.alloc_local(1, "float32")
        pack1 = T.simd.alloc_local(1, "float32")
        acc0[0] = zero
        acc1[0] = zero
        pack0[0] = zero
        pack1[0] = zero
        _chunk_sub(x, 0, c0, acc0, pack0, zero, lanes, zeros_idx, mask)
        _chunk_sub(x, chunk, c1, acc1, pack1, zero, lanes, zeros_idx, mask)
        mk16 = T.simd.vcmps(lanes, T.int32(16), mask, op="eq")
        s0 = T.simd.vselr(T.simd.vcadd(acc0[0], mask), zeros_idx)
        pack0[0] = T.simd.vsel(s0, pack0[0], mk16)
        s1 = T.simd.vselr(T.simd.vcadd(acc1[0], mask), zeros_idx)
        pack1[0] = T.simd.vsel(s1, pack1[0], mk16)
        T.simd.vsts(dest[off], pack0[0], mask)
        T.simd.vsts(dest[off + 64], pack1[0], mask)


@T.macro
def _fine_scan(x, d, out, count, point, begin, chosen, carry, residual: bool):
    """Pass 2: six-step prefix scan over the chosen 64-lane block."""
    with T.SimdVF():
        mask = T.simd.pset(32)
        one = T.simd.pset(32, "PAT_VL1")
        lanes = T.simd.vci(T.int32(0), "int32")
        zero = T.simd.vdup(T.float32(0), "float32")
        missing = T.simd.vdup(T.int32(2147483647), "int32")
        negative = T.simd.vdup(T.int32(-1), "int32")
        indices = T.simd.alloc_local(6, "int32")
        for k in T.unroll(6, explicit=True):
            indices[k] = T.simd.vmaxs(
                T.simd.vadds(lanes, T.int32(-(1 << k)), mask), T.int32(0), mask
            )
        value = T.simd.vld(x[0, chosen * 64])
        if residual:
            value = T.simd.vmax(
                T.simd.vsub(value, T.simd.vld(d[chosen * 64]), mask), zero, mask
            )
        valid = T.simd.update_mask(T.min(64, count - chosen * 64), 32)
        value = T.simd.vsel(value, zero, valid)
        prefix = T.simd.alloc_local(1, "float32")
        first2 = T.simd.alloc_local(1, "int32")
        last2 = T.simd.alloc_local(1, "int32")
        prefix[0] = value
        for k in T.unroll(6, explicit=True):
            shifted = T.simd.vselr(prefix[0], indices[k])
            active = T.simd.vcmps(lanes, T.int32(1 << k), mask, op="ge")
            prefix[0] = T.simd.vadd(prefix[0], T.simd.vsel(shifted, zero, active), mask)
        cdf = T.simd.vadds(prefix[0], carry, mask)
        positive = T.simd.vcmps(value, T.float32(0), mask, op="gt")
        above = T.simd.pand(T.simd.vcmps(cdf, point, mask, op="gt"), positive, mask)
        index = T.simd.vadds(lanes, chosen * 64, mask)
        first2[0] = T.simd.vmin(missing, T.simd.vsel(index, missing, above), mask)
        last2[0] = T.simd.vmax(negative, T.simd.vsel(index, negative, positive), mask)
        f = T.simd.vcmin(first2[0], mask)
        l = T.simd.vcmax(last2[0], mask)
        selected = T.simd.vsel(f, l, T.simd.vcmps(f, count, mask, op="lt"))
        selected = T.simd.vadds(selected, begin, mask)
        T.simd.vsts(out[0], selected, one, extent=1)


@T.macro
def _draw_tile(x, d, out, count, point, begin, residual: bool, bridge_i, bridge_i2, bridge_f):
    """Locate the draw with a cheap block pass, then scan only the chosen block.

    Pass 1 folds each 64-lane block with one ``vcadd`` and follows the running
    total, so it costs a handful of vector ops per block instead of the six-step
    prefix scan.  The block index, the total before it and the last block that
    carries weight cross to scalar code through one full-vector store each;
    pass 2 then runs the six-step scan on the chosen block alone.
    """
    with T.SimdVF():
        mask = T.simd.pset(32)
        zero = T.simd.vdup(T.float32(0), "float32")
        big = T.simd.vdup(T.float32(1.0e38), "float32")
        lanes = T.simd.vci(T.int32(0), "int32")
        missing = T.simd.vdup(T.int32(2147483647), "int32")
        negative = T.simd.vdup(T.int32(-1), "int32")
        cum = T.simd.alloc_local(1, "float32")
        first = T.simd.alloc_local(1, "int32")
        lastp = T.simd.alloc_local(1, "int32")
        carryat = T.simd.alloc_local(1, "float32")
        cum[0] = zero
        first[0] = missing
        lastp[0] = negative
        carryat[0] = big
        for j in T.serial((count + 63) // 64):
            valid = T.simd.update_mask(T.min(64, count - j * 64), 32)
            value = T.simd.vld(x[0, j * 64])
            if residual:
                value = T.simd.vmax(T.simd.vsub(value, T.simd.vld(d[j * 64]), mask), zero, mask)
            value = T.simd.vsel(value, zero, valid)
            block = T.simd.vcadd(value, mask)
            nxt = T.simd.vadd(cum[0], block, mask)
            above = T.simd.vcmps(nxt, point, mask, op="gt")
            idx = T.simd.vadds(lanes, j, mask)
            first[0] = T.simd.vmin(first[0], T.simd.vsel(idx, missing, above), mask)
            carryat[0] = T.simd.vmin(carryat[0], T.simd.vsel(cum[0], big, above), mask)
            # ``block`` has the reduced total in lane 0 and zeros elsewhere, so
            # this lane's flag marks a block that carries any weight at all.
            positive = T.simd.vcmps(block, T.float32(0), mask, op="gt")
            lastp[0] = T.simd.vmax(lastp[0], T.simd.vsel(idx, negative, positive), mask)
            cum[0] = nxt
        # Reduce before the store: reading a loop-carried local directly here can
        # hand the compiler a stale pre-loop value once the loop body grows.
        picked = T.simd.vcmin(first[0], mask)
        weighted = T.simd.vcmax(lastp[0], mask)
        before = T.simd.vcmin(carryat[0], mask)
        T.simd.vsts(bridge_i[0], picked, mask)
        T.simd.vsts(bridge_i2[0], weighted, mask)
        T.simd.vsts(bridge_f[0], before, mask)
        T.simd.mem_bar("VST_VLD")
    blocks = (count + 63) // 64
    chosen = T.alloc_var("int32", init=0)
    carry = T.alloc_var("float32", init=0)
    chosen = T.max(T.if_then_else(bridge_i[0] < blocks, bridge_i[0], bridge_i2[0]), 0)
    carry = T.if_then_else(bridge_i[0] < blocks, bridge_f[0], T.float32(-1.0e38))
    _fine_scan(x, d, out, count, point, begin, chosen, carry, residual)


@T.macro
def _draw_fast(x, out, count, point, begin, bridge_i, bridge_i2, bridge_f):
    """The ``residual=False`` draw: no per-block mask and no ``lastp`` tracking.

    The maskless main loop covers the first ``blocks - 1`` full 64-lane blocks
    and a single masked epilogue handles the last one unconditionally; guarding
    the epilogue with a runtime ``if`` inside the frame miscompiles when the
    main loop is empty (vocab < 64) and made the first launch disagree.  The
    roundoff-only fallback block is found by a rare second frame rather than
    charging three vector ops to every block of every row.  Together measured
    16.9 -> 15.6 us on B=256's ``select``.
    """
    blocks = (count + 63) // 64
    with T.SimdVF():
        mask = T.simd.pset(32)
        zero = T.simd.vdup(T.float32(0), "float32")
        big = T.simd.vdup(T.float32(1.0e38), "float32")
        lanes = T.simd.vci(T.int32(0), "int32")
        missing = T.simd.vdup(T.int32(2147483647), "int32")
        cum = T.simd.alloc_local(1, "float32")
        first = T.simd.alloc_local(1, "int32")
        carryat = T.simd.alloc_local(1, "float32")
        cum[0] = zero
        first[0] = missing
        carryat[0] = big
        for j in T.serial(blocks - 1):
            block = T.simd.vcadd(T.simd.vld(x[0, j * 64]), mask)
            nxt = T.simd.vadd(cum[0], block, mask)
            above = T.simd.vcmps(nxt, point, mask, op="gt")
            idx = T.simd.vadds(lanes, j, mask)
            first[0] = T.simd.vmin(first[0], T.simd.vsel(idx, missing, above), mask)
            carryat[0] = T.simd.vmin(carryat[0], T.simd.vsel(cum[0], big, above), mask)
            cum[0] = nxt
        last = blocks - 1
        valid = T.simd.update_mask(T.min(64, count - last * 64), 32)
        value = T.simd.vsel(T.simd.vld(x[0, last * 64]), zero, valid)
        block = T.simd.vcadd(value, mask)
        nxt = T.simd.vadd(cum[0], block, mask)
        above = T.simd.vcmps(nxt, point, mask, op="gt")
        idx = T.simd.vadds(lanes, last, mask)
        first[0] = T.simd.vmin(first[0], T.simd.vsel(idx, missing, above), mask)
        carryat[0] = T.simd.vmin(carryat[0], T.simd.vsel(cum[0], big, above), mask)
        picked = T.simd.vcmin(first[0], mask)
        before = T.simd.vcmin(carryat[0], mask)
        T.simd.vsts(bridge_i[0], picked, mask)
        T.simd.vsts(bridge_f[0], before, mask)
        T.simd.mem_bar("VST_VLD")
    chosen = T.alloc_var("int32", init=0)
    carry = T.alloc_var("float32", init=0)
    if bridge_i[0] < blocks:
        chosen = T.max(bridge_i[0], 0)
        carry = bridge_f[0]
    else:
        # Roundoff fallback: the last block that carries weight.  Reached only
        # when the chosen chunk's total rounds to zero, so it pays for its own
        # scan rather than charging every row's hot loop.
        with T.SimdVF():
            mask = T.simd.pset(32)
            zero = T.simd.vdup(T.float32(0), "float32")
            lanes = T.simd.vci(T.int32(0), "int32")
            negative = T.simd.vdup(T.int32(-1), "int32")
            lastp = T.simd.alloc_local(1, "int32")
            lastp[0] = negative
            for j in T.serial(blocks - 1):
                block = T.simd.vcadd(T.simd.vld(x[0, j * 64]), mask)
                positive = T.simd.vcmps(block, T.float32(0), mask, op="gt")
                lastp[0] = T.simd.vmax(
                    lastp[0],
                    T.simd.vsel(T.simd.vadds(lanes, j, mask), negative, positive),
                    mask,
                )
            last = blocks - 1
            valid = T.simd.update_mask(T.min(64, count - last * 64), 32)
            value = T.simd.vsel(T.simd.vld(x[0, last * 64]), zero, valid)
            block = T.simd.vcadd(value, mask)
            positive = T.simd.vcmps(block, T.float32(0), mask, op="gt")
            lastp[0] = T.simd.vmax(
                lastp[0],
                T.simd.vsel(T.simd.vadds(lanes, last, mask), negative, positive),
                mask,
            )
            weighted = T.simd.vcmax(lastp[0], mask)
            T.simd.vsts(bridge_i2[0], weighted, mask)
            T.simd.mem_bar("VST_VLD")
        chosen = T.max(bridge_i2[0], 0)
        carry = T.float32(-1.0e38)
    _fine_scan(x, x, out, count, point, begin, chosen, carry, False)
