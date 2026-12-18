"""Generate probe4: 780m (panels=16) 28-block / 32 half-band-task packing.

Packing identical to the perf8 P2 probe (only the baseline changed):
  * blocks 0..3  : two band-0 tasks each -> panels 0..7
  * blocks 4..11 : one band-0 task each  -> panels 8..15
  * blocks 12..27: one band-1 task each  -> panels 0..15
Max block = 2 x band0 = 256 KB; total traffic 1.125 x (band1 re-reads B[0:BL)).

The band bodies keep the current baseline row-panel epilogue structure
(cvh0/coh0 + cvh1/coh1, x1/y1 + x1b/y1b combo double buffering, zh=8) so the
only changed variable is the 28-block half-band packing.
Only the row-panel factory routes panels == 16 to the new halfband factory;
persistent / half_panel / other row-panel shapes stay byte-identical.
"""
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE / "deployed_baseline.py"
OUT = HERE / "probe4_row28_halfband.py"

ROUTE_OLD = """    Q, N, G = chunk_len, d_state, n_groups
    S = num_chunks * Q
    grid = batch * num_chunks * n_groups
"""

ROUTE_NEW = """    panels_route = batch * num_chunks * n_groups
    if panels_route == 16:
        return _ssd_chunk_coupling_kernel_row_halfband(
            batch, num_chunks, n_groups, chunk_len, d_state, dtype
        )
    Q, N, G = chunk_len, d_state, n_groups
    S = num_chunks * Q
    grid = batch * num_chunks * n_groups
"""

FACTORY_ANCHOR = """@functools.lru_cache(maxsize=32)
def _ssd_chunk_coupling_kernel_row_panel(batch, num_chunks, n_groups, chunk_len, d_state, dtype):
"""


def band0_body(ind):
    i = " " * ind
    return f"""{i}T.copy(cl1a[0:SB, :], x1)
{i}T.copy(bl1a[0:SB, :], y1)
{i}T.gemm(x1, y1, b0, transpose_B=True, clear_accum=True)
{i}T.dual_copy(b0, cvh0)
{i}_corner_epilogue_simd(cvh0, coh0, cd, SH, SB, dtype)
{i}T.dual_copy(coh0, cb[bb, bc, bg, 0:SB, 0:SB])
{i}T.copy(cl1a[SB : 2 * SB, :], x1b)
{i}T.copy(bl1a[0:SB, :], y1b)
{i}T.gemm(x1b, y1b, b1, transpose_B=True, clear_accum=True)
{i}T.copy(b1, cb[bb, bc, bg, SB : 2 * SB, 0:SB])
{i}T.copy(cl1a[SB : 2 * SB, :], x1)
{i}T.copy(bl1a[SB : 2 * SB, :], y1)
{i}T.gemm(x1, y1, b2, transpose_B=True, clear_accum=True)
{i}T.dual_copy(b2, cvh1)
{i}_corner_epilogue_simd(cvh1, coh1, cd, SH, SB, dtype)
{i}T.dual_copy(coh1, cb[bb, bc, bg, SB : 2 * SB, SB : 2 * SB])
{i}with T.SimtVF(threads=128):
{i}    for i, j in T.Parallel(zh, SB):
{i}        zc[i, j] = T.cast(T.float32(0.0), dtype)
{i}for z in range(SB // (2 * zh)):
{i}    T.dual_copy(
{i}        zc,
{i}        cb[bb, bc, bg, z * 2 * zh : (z + 1) * 2 * zh, SB : 2 * SB],
{i}    )
{i}with T.SimtVF(threads=128):
{i}    for i, j in T.Parallel(zh, BL):
{i}        zq[i, j] = T.cast(T.float32(0.0), dtype)
{i}for z in range(BL // (2 * zh)):
{i}    T.dual_copy(
{i}        zq,
{i}        cb[bb, bc, bg, z * 2 * zh : (z + 1) * 2 * zh, BL : 2 * BL],
{i}    )
"""


def band1_body(ind):
    i = " " * ind
    return f"""{i}T.copy(cl1b, x0)
{i}T.copy(bl1a, y0)
{i}T.gemm(x0, y0, a1, transpose_B=True, clear_accum=True)
{i}T.copy(a1, cb[bb, bc, bg, BL : 2 * BL, 0:BL])
{i}T.copy(cl1b[0:SB, :], x1b)
{i}T.copy(bl1b[0:SB, :], y1b)
{i}T.gemm(x1b, y1b, b0, transpose_B=True, clear_accum=True)
{i}T.dual_copy(b0, cvh0)
{i}_corner_epilogue_simd(cvh0, coh0, cd, SH, SB, dtype)
{i}T.dual_copy(coh0, cb[bb, bc, bg, BL : BL + SB, BL : BL + SB])
{i}T.copy(cl1b[SB : 2 * SB, :], x1)
{i}T.copy(bl1b[0:SB, :], y1)
{i}T.gemm(x1, y1, b1, transpose_B=True, clear_accum=True)
{i}T.copy(b1, cb[bb, bc, bg, BL + SB : 2 * BL, BL : BL + SB])
{i}T.copy(cl1b[SB : 2 * SB, :], x1b)
{i}T.copy(bl1b[SB : 2 * SB, :], y1b)
{i}T.gemm(x1b, y1b, b2, transpose_B=True, clear_accum=True)
{i}T.dual_copy(b2, cvh1)
{i}_corner_epilogue_simd(cvh1, coh1, cd, SH, SB, dtype)
{i}T.dual_copy(coh1, cb[bb, bc, bg, BL + SB : 2 * BL, BL + SB : 2 * BL])
{i}with T.SimtVF(threads=128):
{i}    for i, j in T.Parallel(zh, SB):
{i}        zc[i, j] = T.cast(T.float32(0.0), dtype)
{i}for z in range(SB // (2 * zh)):
{i}    T.dual_copy(
{i}        zc,
{i}        cb[bb, bc, bg,
{i}           BL + z * 2 * zh : BL + (z + 1) * 2 * zh, BL + SB : 2 * BL],
{i}    )
"""


def factory_text():
    b0_loop = band0_body(20)
    b0_single = band0_body(16)
    b1_single = band1_body(16)
    return f'''@functools.lru_cache(maxsize=32)
def _ssd_chunk_coupling_kernel_row_halfband(batch, num_chunks, n_groups, chunk_len,
                                            d_state, dtype):
    """probe4: 780m (panels=16) packed as 32 half-band tasks on 28 blocks.

    Same packing as the perf8 P2 probe: 4 blocks carry 2x band-0, 24 blocks
    carry one task (8 band-0 + 16 band-1).  Max block 256 KB; total 1.125x.
    Band bodies keep the baseline row-panel combo double buffering
    (cvh0/coh0 + cvh1/coh1, x1/y1 + x1b/y1b, zh=8).
    """
    BL, _ = _tile_shape(chunk_len, d_state)
    if chunk_len // BL != 2:
        return _ssd_chunk_coupling_kernel_v3(
            batch, num_chunks, n_groups, chunk_len, d_state, dtype
        )
    Q, N, G = chunk_len, d_state, n_groups
    S = num_chunks * Q
    panels = batch * num_chunks * n_groups
    assert panels == 16, panels
    nb = 28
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
            cd = T.cast(sid, "int32") * SH

            if bid < 4:
                for w in T.serial(2):
                    pid = 2 * bid + w
                    bb = pid // (num_chunks * G)
                    cg = pid % (num_chunks * G)
                    bc = cg // G
                    bg = cg % G
                    T.copy(C_mat[bb, bc * Q : bc * Q + BL, bg, 0:N], cl1a)
                    T.copy(B_mat[bb, bc * Q : bc * Q + BL, bg, 0:N], bl1a)
{b0_loop}
            elif bid < 12:
                pid = bid + 4
                bb = pid // (num_chunks * G)
                cg = pid % (num_chunks * G)
                bc = cg // G
                bg = cg % G
                T.copy(C_mat[bb, bc * Q : bc * Q + BL, bg, 0:N], cl1a)
                T.copy(B_mat[bb, bc * Q : bc * Q + BL, bg, 0:N], bl1a)
{b0_single}
            else:
                pid = bid - 12
                bb = pid // (num_chunks * G)
                cg = pid % (num_chunks * G)
                bc = cg // G
                bg = cg % G
                T.copy(C_mat[bb, bc * Q + BL : bc * Q + 2 * BL, bg, 0:N], cl1b)
                T.copy(B_mat[bb, bc * Q : bc * Q + BL, bg, 0:N], bl1a)
                T.copy(B_mat[bb, bc * Q + BL : bc * Q + 2 * BL, bg, 0:N], bl1b)
{b1_single}

    return tilelang.compile(main, target="ascend", out_idx=-1)


'''


def main():
    src = BASE.read_text(encoding="utf-8")
    if ROUTE_OLD not in src:
        raise SystemExit("row_panel Q,N,G block not found")
    src = src.replace(ROUTE_OLD, ROUTE_NEW, 1)
    anchor = FACTORY_ANCHOR
    if anchor not in src:
        raise SystemExit("row_panel factory anchor not found")
    src = src.replace(anchor, factory_text() + anchor, 1)
    OUT.write_text(src, encoding="utf-8")
    print(f"wrote {OUT.name}")


if __name__ == "__main__":
    main()
