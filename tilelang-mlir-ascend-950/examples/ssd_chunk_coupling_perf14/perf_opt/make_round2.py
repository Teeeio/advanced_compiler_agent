"""Generate round-2 candidates from the current best (SSDChunkCouplingFwdOp.py).

Branches (one major change each, all derived from the merged round-1 best):
  A: row_panel  -- hoist all zero-writeback blocks to the top of the block
                   (overlap AIV zero stores with AIC load/compute).
  B: row_panel  -- offload zero-writeback to the 12 idle blocks (grid = 28 for
                   panels <= 16: bid < panels computes without zeros, bid >=
                   panels writes the panel's exact-zero region).
  C: half_panel -- statically expand the light (2-task) branch into lightA /
                   lightB with six independent per-task L1 slots and hoisted
                   loads (removes the runtime r branch + L1 WAR serialization).
  D: half_panel -- hoist the heavy branch's three zero-writeback blocks to the
                   top of the heavy branch.
"""

import sys

BASE = "SSDChunkCouplingFwdOp.py"


def find_factory_span(src, marker):
    pos = src.find(marker)
    if pos < 0:
        raise SystemExit(f"marker not found: {marker}")
    start = src.rfind("@functools.lru_cache", 0, pos)
    end = src.find("\n\n\n", pos)
    return start, end


# ---------------------------------------------------------------------------
# A: row_panel zero hoist
# ---------------------------------------------------------------------------
ROW_ZERO_BAND0 = """            # (0,1) 64x64 strictly upper -> exact zeros
            with T.SimtVF(threads=128):
                for i, j in T.Parallel(zh, SB):
                    zc[i, j] = T.cast(T.float32(0.0), dtype)
            for z in range(SB // (2 * zh)):
                T.dual_copy(zc, cb[bb, bc, bg, z * 2 * zh : (z + 1) * 2 * zh, SB : 2 * SB])

"""

ROW_ZERO_BAND1 = """            with T.SimtVF(threads=128):
                for i, j in T.Parallel(zh, SB):
                    zc[i, j] = T.cast(T.float32(0.0), dtype)
            for z in range(SB // (2 * zh)):
                T.dual_copy(
                    zc, cb[bb, bc, bg, BL + z * 2 * zh : BL + (z + 1) * 2 * zh, BL + SB : 2 * BL]
                )

"""

ROW_ZERO_TILE01 = """            # ================= tile (0, 1): strictly upper 128 -> zeros ==
            with T.SimtVF(threads=128):
                for i, j in T.Parallel(zh, BL):
                    zq[i, j] = T.cast(T.float32(0.0), dtype)
            for z in range(BL // (2 * zh)):
                T.dual_copy(zq, cb[bb, bc, bg, z * 2 * zh : (z + 1) * 2 * zh, BL : 2 * BL])

"""

ROW_HOIST_ANCHOR = """            sid = T.call_extern("int64", "asc_get_sub_block_id")
            cd = T.cast(sid, "int32") * SH      # corner keep boundary

"""


def make_A(src):
    start, end = find_factory_span(src, "def _ssd_chunk_coupling_kernel_row_panel(")
    seg = src[start:end]
    for blk in (ROW_ZERO_BAND0, ROW_ZERO_BAND1, ROW_ZERO_TILE01):
        assert seg.count(blk) == 1, ("A block count", blk[:50], seg.count(blk))
        seg = seg.replace(blk, "", 1)
    assert seg.count(ROW_HOIST_ANCHOR) == 1
    hoisted = (
        ROW_HOIST_ANCHOR
        + ROW_ZERO_BAND0
        + ROW_ZERO_BAND1
        + ROW_ZERO_TILE01
    )
    seg = seg.replace(ROW_HOIST_ANCHOR, hoisted, 1)
    return src[:start] + seg + src[end:]


# ---------------------------------------------------------------------------
# B: row_panel zero writeback offload to idle blocks (grid=28, panels<=16)
# ---------------------------------------------------------------------------
ROW_PANEL_BODY_COMPUTE = """                bb = bid // (num_chunks * G)
                cg = bid % (num_chunks * G)
                bc = cg // G
                bg = cg % G

                # only the first half of each panel is needed to start band 0;
                # the second half loads while band 0 computes.
                T.copy(C_mat[bb, bc * Q : bc * Q + BL, bg, 0:N], cl1a)
                T.copy(B_mat[bb, bc * Q : bc * Q + BL, bg, 0:N], bl1a)

                # ================= diagonal band at rows/cols [0, BL) ========
                # (0,0) corner 64x64 -> masked
                T.copy(cl1a[0:SB, :], x1)
                T.copy(bl1a[0:SB, :], y1)
                T.gemm(x1, y1, b0, transpose_B=True, clear_accum=True)
                T.dual_copy(b0, cvh0)
                _corner_epilogue_simd(cvh0, coh0, cd, SH, SB, dtype)
                T.dual_copy(coh0, cb[bb, bc, bg, 0:SB, 0:SB])
                # (1,0) 64x64 strictly lower -> fixpipe
                T.copy(cl1a[SB : 2 * SB, :], x1b)
                T.copy(bl1a[0:SB, :], y1b)
                T.gemm(x1b, y1b, b1, transpose_B=True, clear_accum=True)
                T.copy(b1, cb[bb, bc, bg, SB : 2 * SB, 0:SB])
                # (1,1) corner 64x64 -> masked
                T.copy(cl1a[SB : 2 * SB, :], x1)
                T.copy(bl1a[SB : 2 * SB, :], y1)
                T.gemm(x1, y1, b2, transpose_B=True, clear_accum=True)
                T.dual_copy(b2, cvh1)
                _corner_epilogue_simd(cvh1, coh1, cd, SH, SB, dtype)
                T.dual_copy(coh1, cb[bb, bc, bg, SB : 2 * SB, SB : 2 * SB])

                T.copy(C_mat[bb, bc * Q + BL : bc * Q + 2 * BL, bg, 0:N], cl1b)
                T.copy(B_mat[bb, bc * Q + BL : bc * Q + 2 * BL, bg, 0:N], bl1b)

                # ================= tile (1, 0): strictly lower 128 -> fixpipe =
                T.copy(cl1b, x0)
                T.copy(bl1a, y0)
                T.gemm(x0, y0, a1, transpose_B=True, clear_accum=True)
                T.copy(a1, cb[bb, bc, bg, BL : 2 * BL, 0:BL])

                # ================= diagonal band at rows/cols [BL, 2*BL) =====
                T.copy(cl1b[0:SB, :], x1b)
                T.copy(bl1b[0:SB, :], y1b)
                T.gemm(x1b, y1b, b0, transpose_B=True, clear_accum=True)
                T.dual_copy(b0, cvh0)
                _corner_epilogue_simd(cvh0, coh0, cd, SH, SB, dtype)
                T.dual_copy(coh0, cb[bb, bc, bg, BL : BL + SB, BL : BL + SB])

                T.copy(cl1b[SB : 2 * SB, :], x1)
                T.copy(bl1b[0:SB, :], y1)
                T.gemm(x1, y1, b1, transpose_B=True, clear_accum=True)
                T.copy(b1, cb[bb, bc, bg, BL + SB : 2 * BL, BL : BL + SB])

                T.copy(cl1b[SB : 2 * SB, :], x1b)
                T.copy(bl1b[SB : 2 * SB, :], y1b)
                T.gemm(x1b, y1b, b2, transpose_B=True, clear_accum=True)
                T.dual_copy(b2, cvh1)
                _corner_epilogue_simd(cvh1, coh1, cd, SH, SB, dtype)
                T.dual_copy(coh1, cb[bb, bc, bg, BL + SB : 2 * BL, BL + SB : 2 * BL])
"""

ROW_PANEL_OFFLOAD_FACTORY = '''@functools.lru_cache(maxsize=32)
def _ssd_chunk_coupling_kernel_row_panel_offload(batch, num_chunks, n_groups,
                                                 chunk_len, d_state, dtype):
    """Row-panel + exact-zero writeback offloaded to the idle blocks."""
    BL, _ = _tile_shape(chunk_len, d_state)
    if chunk_len // BL != 2:
        return _ssd_chunk_coupling_kernel_v3(
            batch, num_chunks, n_groups, chunk_len, d_state, dtype
        )

    Q, N, G = chunk_len, d_state, n_groups
    S = num_chunks * Q
    panels = batch * num_chunks * n_groups
    nb = TUNED_OFFLOAD_GRID
    assert 0 < panels < nb, (panels, nb)
    nzero = nb - panels
    c_shape = (batch, S, G, N)
    cb_shape = (batch, num_chunks, G, Q, Q)
    SB = BL // 2        # 64: sub-tile edge
    SH = SB // 2        # 32 rows per AIV for a 64x64 sub-tile
    zh = TUNED_ZERO_SLICE

    @T.prim_func
    def main(
        C_mat: T.Tensor(c_shape, dtype),
        B_mat: T.Tensor(c_shape, dtype),
        cb: T.Tensor(cb_shape, dtype),
    ):
        with T.Kernel(nb) as bid:
            cl1a = T.alloc_l1((BL, N), dtype)
            cl1b = T.alloc_l1((BL, N), dtype)
            bl1a = T.alloc_l1((BL, N), dtype)
            bl1b = T.alloc_l1((BL, N), dtype)
            x0 = T.alloc_l0a((BL, N), dtype)
            y0 = T.alloc_l0b((BL, N), dtype)
            x1 = T.alloc_l0a((SB, N), dtype)
            y1 = T.alloc_l0b((SB, N), dtype)
            x1b = T.alloc_l0a((SB, N), dtype)
            y1b = T.alloc_l0b((SB, N), dtype)
            a1 = T.alloc_l0c((BL, BL), "float32")
            b0 = T.alloc_l0c((SB, SB), "float32")
            b1 = T.alloc_l0c((SB, SB), "float32")
            b2 = T.alloc_l0c((SB, SB), "float32")
            cvh0 = T.alloc_shared((SH, SB), "float32")
            coh0 = T.alloc_shared((SH, SB), dtype)
            cvh1 = T.alloc_shared((SH, SB), "float32")
            coh1 = T.alloc_shared((SH, SB), dtype)
            zq = T.alloc_shared((zh, BL), dtype)
            zc = T.alloc_shared((zh, SB), dtype)
            sid = T.call_extern("int64", "asc_get_sub_block_id")
            cd = T.cast(sid, "int32") * SH      # corner keep boundary

            if bid < panels:
__COMPUTE_BODY__
            else:
                zidx = bid - panels
                nlocal = T.if_then_else(
                    zidx < panels, T.ceildiv(panels - zidx, nzero), 0
                )
                for w in T.serial(nlocal):
                    pid_z = zidx + w * nzero
                    bb_z = pid_z // (num_chunks * G)
                    cg_z = pid_z % (num_chunks * G)
                    bc_z = cg_z // G
                    bg_z = cg_z % G
                    with T.SimtVF(threads=128):
                        for i, j in T.Parallel(zh, SB):
                            zc[i, j] = T.cast(T.float32(0.0), dtype)
                    for z in range(SB // (2 * zh)):
                        T.dual_copy(
                            zc,
                            cb[bb_z, bc_z, bg_z, z * 2 * zh : (z + 1) * 2 * zh, SB : 2 * SB],
                        )
                    for z in range(SB // (2 * zh)):
                        T.dual_copy(
                            zc,
                            cb[bb_z, bc_z, bg_z,
                               BL + z * 2 * zh : BL + (z + 1) * 2 * zh, BL + SB : 2 * BL],
                        )
                    with T.SimtVF(threads=128):
                        for i, j in T.Parallel(zh, BL):
                            zq[i, j] = T.cast(T.float32(0.0), dtype)
                    for z in range(BL // (2 * zh)):
                        T.dual_copy(
                            zq,
                            cb[bb_z, bc_z, bg_z, z * 2 * zh : (z + 1) * 2 * zh, BL : 2 * BL],
                        )

    return tilelang.compile(main, target="ascend", out_idx=-1)
'''


def make_B(src):
    body = ROW_PANEL_BODY_COMPUTE.replace("\n", "\n    ")
    # body lines are authored at 16-space indent inside the if; keep 16 spaces
    body = ROW_PANEL_BODY_COMPUTE
    factory = ROW_PANEL_OFFLOAD_FACTORY.replace("__COMPUTE_BODY__", body.rstrip("\n"))
    anchor = "@functools.lru_cache(maxsize=32)\ndef _ssd_chunk_coupling_kernel_row_panel("
    assert src.count(anchor) == 1
    src = src.replace(anchor, factory + "\n\n\n" + anchor, 1)
    const_anchor = "TUNED_ZERO_SLICE = 8         # rows of the UB zero buffer used for upper tiles\n"
    assert src.count(const_anchor) == 1
    src = src.replace(
        const_anchor,
        const_anchor
        + "TUNED_OFFLOAD_GRID = 28       # grid with zero-writeback blocks (panels <= 16)\n"
        + "TUNED_ZERO_OFFLOAD_MAX_PANELS = 16  # spare blocks exist: panels < 28\n",
        1,
    )
    disp_anchor = """    panels = batch * num_chunks * n_groups
    if panels > TUNED_PERSISTENT_MIN_PANELS:
        if panels <= TUNED_HALF_PANEL_MAX:
            return _ssd_chunk_coupling_kernel_half_panel(
                batch, num_chunks, n_groups, chunk_len, d_state, dtype
            )
        return _ssd_chunk_coupling_kernel_persistent(
            batch, num_chunks, n_groups, chunk_len, d_state, dtype
        )
    return _ssd_chunk_coupling_kernel_row_panel(
        batch, num_chunks, n_groups, chunk_len, d_state, dtype
    )"""
    assert src.count(disp_anchor) == 1
    src = src.replace(
        disp_anchor,
        """    panels = batch * num_chunks * n_groups
    if panels > TUNED_PERSISTENT_MIN_PANELS:
        if panels <= TUNED_HALF_PANEL_MAX:
            return _ssd_chunk_coupling_kernel_half_panel(
                batch, num_chunks, n_groups, chunk_len, d_state, dtype
            )
        return _ssd_chunk_coupling_kernel_persistent(
            batch, num_chunks, n_groups, chunk_len, d_state, dtype
        )
    if panels <= TUNED_ZERO_OFFLOAD_MAX_PANELS:
        return _ssd_chunk_coupling_kernel_row_panel_offload(
            batch, num_chunks, n_groups, chunk_len, d_state, dtype
        )
    return _ssd_chunk_coupling_kernel_row_panel(
        batch, num_chunks, n_groups, chunk_len, d_state, dtype
    )""",
        1,
    )
    return src


# ---------------------------------------------------------------------------
# C: half_panel light static expansion (lightA / lightB, 6 L1 slots, hoisted)
# ---------------------------------------------------------------------------
def band0_lines(cbuf, bbuf, pv, ind):
    p = " " * ind
    return f"""{p}T.copy({cbuf}[0:SB, :], x1)
{p}T.copy({bbuf}[0:SB, :], y1)
{p}T.gemm(x1, y1, b0, transpose_B=True, clear_accum=True)
{p}T.dual_copy(b0, cvh)
{p}_corner_epilogue_simd(cvh, coh, cd, SH, SB, dtype)
{p}T.dual_copy(coh, cb[{pv}bb, {pv}bc, {pv}bg, 0:SB, 0:SB])
{p}T.copy({cbuf}[SB : 2 * SB, :], x1)
{p}T.copy({bbuf}[0:SB, :], y1)
{p}T.gemm(x1, y1, b1, transpose_B=True, clear_accum=True)
{p}T.copy(b1, cb[{pv}bb, {pv}bc, {pv}bg, SB : 2 * SB, 0:SB])
{p}T.copy({cbuf}[SB : 2 * SB, :], x1)
{p}T.copy({bbuf}[SB : 2 * SB, :], y1)
{p}T.gemm(x1, y1, b2, transpose_B=True, clear_accum=True)
{p}T.dual_copy(b2, cvh)
{p}_corner_epilogue_simd(cvh, coh, cd, SH, SB, dtype)
{p}T.dual_copy(coh, cb[{pv}bb, {pv}bc, {pv}bg, SB : 2 * SB, SB : 2 * SB])
{p}with T.SimtVF(threads=128):
{p}    for ii, jj in T.Parallel(zh, SB):
{p}        zc[ii, jj] = T.cast(T.float32(0.0), dtype)
{p}for z in range(SB // (2 * zh)):
{p}    T.dual_copy(
{p}        zc,
{p}        cb[{pv}bb, {pv}bc, {pv}bg, z * 2 * zh : (z + 1) * 2 * zh, SB : 2 * SB],
{p}    )
{p}with T.SimtVF(threads=128):
{p}    for ii, jj in T.Parallel(zh, BL):
{p}        zq[ii, jj] = T.cast(T.float32(0.0), dtype)
{p}for z in range(BL // (2 * zh)):
{p}    T.dual_copy(
{p}        zq,
{p}        cb[{pv}bb, {pv}bc, {pv}bg, z * 2 * zh : (z + 1) * 2 * zh, BL : 2 * BL],
{p}    )"""


def band1_lines(cbuf, b0buf, b1buf, pv, ind):
    p = " " * ind
    return f"""{p}T.copy({cbuf}, x0)
{p}T.copy({b0buf}, y0)
{p}T.gemm(x0, y0, a1, transpose_B=True, clear_accum=True)
{p}T.copy(a1, cb[{pv}bb, {pv}bc, {pv}bg, BL : 2 * BL, 0:BL])
{p}T.copy({cbuf}[0:SB, :], x1)
{p}T.copy({b1buf}[0:SB, :], y1)
{p}T.gemm(x1, y1, b0, transpose_B=True, clear_accum=True)
{p}T.dual_copy(b0, cvh)
{p}_corner_epilogue_simd(cvh, coh, cd, SH, SB, dtype)
{p}T.dual_copy(coh, cb[{pv}bb, {pv}bc, {pv}bg, BL : BL + SB, BL : BL + SB])
{p}T.copy({cbuf}[SB : 2 * SB, :], x1)
{p}T.copy({b1buf}[0:SB, :], y1)
{p}T.gemm(x1, y1, b1, transpose_B=True, clear_accum=True)
{p}T.copy(b1, cb[{pv}bb, {pv}bc, {pv}bg, BL + SB : 2 * BL, BL : BL + SB])
{p}T.copy({cbuf}[SB : 2 * SB, :], x1)
{p}T.copy({b1buf}[SB : 2 * SB, :], y1)
{p}T.gemm(x1, y1, b2, transpose_B=True, clear_accum=True)
{p}T.dual_copy(b2, cvh)
{p}_corner_epilogue_simd(cvh, coh, cd, SH, SB, dtype)
{p}T.dual_copy(coh, cb[{pv}bb, {pv}bc, {pv}bg, BL + SB : 2 * BL, BL + SB : 2 * BL])
{p}with T.SimtVF(threads=128):
{p}    for ii, jj in T.Parallel(zh, SB):
{p}        zc[ii, jj] = T.cast(T.float32(0.0), dtype)
{p}for z in range(SB // (2 * zh)):
{p}    T.dual_copy(
{p}        zc,
{p}        cb[{pv}bb, {pv}bc, {pv}bg,
{p}           BL + z * 2 * zh : BL + (z + 1) * 2 * zh, BL + SB : 2 * BL],
{p}    )"""


def decode_lines(pid_expr, pv, ind):
    p = " " * ind
    return f"""{p}{pv}p = {pid_expr}
{p}{pv}bb = {pv}p // (num_chunks * G)
{p}{pv}cg = {pv}p % (num_chunks * G)
{p}{pv}bc = {pv}cg // G
{p}{pv}bg = {pv}cg % G"""


def make_C(src):
    start, end = find_factory_span(src, "def _ssd_chunk_coupling_kernel_half_panel(")
    seg = src[start:end]
    old_l1 = """            # light-block loop buffers (unchanged layout)
            cl1a = T.alloc_l1((BL, N), dtype)
            cl1b = T.alloc_l1((BL, N), dtype)
            bl1a = T.alloc_l1((BL, N), dtype)
            bl1b = T.alloc_l1((BL, N), dtype)
"""
    new_l1 = """            # light-block per-task L1 slots (static two-task light paths)
            li_0 = T.alloc_l1((BL, N), dtype)
            li_1 = T.alloc_l1((BL, N), dtype)
            li_2 = T.alloc_l1((BL, N), dtype)
            li_3 = T.alloc_l1((BL, N), dtype)
            li_4 = T.alloc_l1((BL, N), dtype)
            li_5 = T.alloc_l1((BL, N), dtype)
"""
    assert seg.count(old_l1) == 1
    seg = seg.replace(old_l1, new_l1, 1)
    light_anchor = "            else:\n                j = bid - N3\n"
    assert seg.count(light_anchor) == 1
    li = seg.find(light_anchor)
    tail = seg.find("\n\n    return tilelang.compile", li)
    assert tail > 0
    I = 20  # body indentation inside if j < B0REST / else
    j2 = 16
    lines = ["            else:",
             "                j = bid - N3",
             "                if j < B0REST:",
             "                    # lightA: task0 = band0 of panel (3*N3+j); task1 = band1 of panel j"]
    lines.append(decode_lines("3 * N3 + j", "a0_", I))
    lines.append(decode_lines("j", "a1_", I))
    # hoisted loads (5 independent slots)
    lines.append(f"{' '*I}T.copy(C_mat[a0_bb, a0_bc * Q : a0_bc * Q + BL, a0_bg, 0:N], li_0)")
    lines.append(f"{' '*I}T.copy(B_mat[a0_bb, a0_bc * Q : a0_bc * Q + BL, a0_bg, 0:N], li_1)")
    lines.append(f"{' '*I}T.copy(C_mat[a1_bb, a1_bc * Q + BL : a1_bc * Q + 2 * BL, a1_bg, 0:N], li_2)")
    lines.append(f"{' '*I}T.copy(B_mat[a1_bb, a1_bc * Q : a1_bc * Q + BL, a1_bg, 0:N], li_3)")
    lines.append(f"{' '*I}T.copy(B_mat[a1_bb, a1_bc * Q + BL : a1_bc * Q + 2 * BL, a1_bg, 0:N], li_4)")
    lines.append(band0_lines("li_0", "li_1", "a0_", I))
    lines.append(band1_lines("li_2", "li_3", "li_4", "a1_", I))
    lines.append("                else:")
    lines.append("                    # lightB: two band1 tasks (panels j and j+N24)")
    lines.append(decode_lines("j", "b0_", I))
    lines.append(decode_lines("j + N24", "b1_", I))
    lines.append(f"{' '*I}T.copy(C_mat[b0_bb, b0_bc * Q + BL : b0_bc * Q + 2 * BL, b0_bg, 0:N], li_0)")
    lines.append(f"{' '*I}T.copy(B_mat[b0_bb, b0_bc * Q : b0_bc * Q + BL, b0_bg, 0:N], li_1)")
    lines.append(f"{' '*I}T.copy(B_mat[b0_bb, b0_bc * Q + BL : b0_bc * Q + 2 * BL, b0_bg, 0:N], li_2)")
    lines.append(f"{' '*I}T.copy(C_mat[b1_bb, b1_bc * Q + BL : b1_bc * Q + 2 * BL, b1_bg, 0:N], li_3)")
    lines.append(f"{' '*I}T.copy(B_mat[b1_bb, b1_bc * Q : b1_bc * Q + BL, b1_bg, 0:N], li_4)")
    lines.append(f"{' '*I}T.copy(B_mat[b1_bb, b1_bc * Q + BL : b1_bc * Q + 2 * BL, b1_bg, 0:N], li_5)")
    lines.append(band1_lines("li_0", "li_1", "li_2", "b0_", I))
    lines.append(band1_lines("li_3", "li_4", "li_5", "b1_", I))
    new_light = "\n".join(lines)
    seg = seg[:li] + new_light + seg[tail:]
    return src[:start] + seg + src[end:]


# ---------------------------------------------------------------------------
# D: half_panel heavy branch zero hoist
# ---------------------------------------------------------------------------
def make_D(src):
    start, end = find_factory_span(src, "def _ssd_chunk_coupling_kernel_half_panel(")
    seg = src[start:end]
    # heavy branch zero blocks, per task k
    def zblock(k):
        return f"""                with T.SimtVF(threads=128):
                    for i, j in T.Parallel(zh, SB):
                        zc[i, j] = T.cast(T.float32(0.0), dtype)
                for z in range(SB // (2 * zh)):
                    T.dual_copy(
                        zc,
                        cb[bb_{k}, bc_{k}, bg_{k}, z * 2 * zh : (z + 1) * 2 * zh, SB : 2 * SB],
                    )
                with T.SimtVF(threads=128):
                    for i, j in T.Parallel(zh, BL):
                        zq[i, j] = T.cast(T.float32(0.0), dtype)
                for z in range(BL // (2 * zh)):
                    T.dual_copy(
                        zq,
                        cb[bb_{k}, bc_{k}, bg_{k}, z * 2 * zh : (z + 1) * 2 * zh, BL : 2 * BL],
                    )
"""
    zblocks = [zblock(k) for k in range(3)]
    for zb in zblocks:
        assert seg.count(zb) == 1, ("D zblock", seg.count(zb))
        seg = seg.replace(zb, "", 1)
    # insert all three zero blocks right after the 3rd panel decode (bg_2 line)
    anchor = """                bg_2 = cg_2 % G
"""
    assert seg.count(anchor) == 1
    seg = seg.replace(anchor, anchor + "\n".join(zblocks), 1)
    return src[:start] + seg + src[end:]


def main():
    src = open(BASE).read()
    for name, fn in (("A", make_A), ("B", make_B), ("C", make_C), ("D", make_D)):
        out = f"SSDChunkCouplingFwdOp_round2_{name}.py"
        new = fn(src)
        open(out, "w").write(new)
        print(f"wrote {out} ({len(new)} bytes)")


if __name__ == "__main__":
    main()
