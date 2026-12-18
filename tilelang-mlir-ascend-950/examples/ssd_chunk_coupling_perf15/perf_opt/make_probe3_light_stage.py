"""Generate probe3: 2p7b half-panel light-block static expansion + L1 staging.

Only the light-block branch of ``_ssd_chunk_coupling_kernel_half_panel`` is
rewritten (the heavy branch, row-panel and persistent factories are untouched):
  * the two light tasks per block are statically unrolled and driven by
    ``j < B0REST`` (lightA: band0 + band1; lightB: two band1 tasks);
  * each light task gets dedicated L1 slots (lcl0/lcl1 + lbl0_*/lbl1_*) and all
    loads are hoisted to the top of the block, mirroring the perf12 heavy path.
"""
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE / "deployed_baseline.py"
OUT = HERE / "probe3_half_lightstage.py"

DECL_OLD = """            # light-block loop buffers (unchanged layout)
            cl1a = T.alloc_l1((BL, N), dtype)
            cl1b = T.alloc_l1((BL, N), dtype)
            bl1a = T.alloc_l1((BL, N), dtype)
            bl1b = T.alloc_l1((BL, N), dtype)
"""

DECL_NEW = """            # light-block per-task L1 staging (probe3: static expansion)
            lcl0 = T.alloc_l1((BL, N), dtype)
            lcl1 = T.alloc_l1((BL, N), dtype)
            lbl0_0 = T.alloc_l1((BL, N), dtype)
            lbl0_1 = T.alloc_l1((BL, N), dtype)
            lbl1_0 = T.alloc_l1((BL, N), dtype)
            lbl1_1 = T.alloc_l1((BL, N), dtype)
"""

START = """            else:
                j = bid - N3
"""

END = "    return tilelang.compile(main, target=\"ascend\", out_idx=-1)"


def band0_body(bb, bc, bg, cl, bl):
    """Straight-line band-0 body (loads already hoisted)."""
    i = " " * 20
    return f"""{i}T.copy({cl}[0:SB, :], x1)
{i}T.copy({bl}[0:SB, :], y1)
{i}T.gemm(x1, y1, b0, transpose_B=True, clear_accum=True)
{i}T.dual_copy(b0, cvh)
{i}_corner_epilogue_simd(cvh, coh, cd, SH, SB, dtype)
{i}T.dual_copy(coh, cb[{bb}, {bc}, {bg}, 0:SB, 0:SB])
{i}T.copy({cl}[SB : 2 * SB, :], x1)
{i}T.copy({bl}[0:SB, :], y1)
{i}T.gemm(x1, y1, b1, transpose_B=True, clear_accum=True)
{i}T.copy(b1, cb[{bb}, {bc}, {bg}, SB : 2 * SB, 0:SB])
{i}T.copy({cl}[SB : 2 * SB, :], x1)
{i}T.copy({bl}[SB : 2 * SB, :], y1)
{i}T.gemm(x1, y1, b2, transpose_B=True, clear_accum=True)
{i}T.dual_copy(b2, cvh)
{i}_corner_epilogue_simd(cvh, coh, cd, SH, SB, dtype)
{i}T.dual_copy(coh, cb[{bb}, {bc}, {bg}, SB : 2 * SB, SB : 2 * SB])
{i}with T.SimtVF(threads=128):
{i}    for i, jj in T.Parallel(zh, SB):
{i}        zc[i, jj] = T.cast(T.float32(0.0), dtype)
{i}for z in range(SB // (2 * zh)):
{i}    T.dual_copy(
{i}        zc,
{i}        cb[{bb}, {bc}, {bg}, z * 2 * zh : (z + 1) * 2 * zh, SB : 2 * SB],
{i}    )
{i}with T.SimtVF(threads=128):
{i}    for i, jj in T.Parallel(zh, BL):
{i}        zq[i, jj] = T.cast(T.float32(0.0), dtype)
{i}for z in range(BL // (2 * zh)):
{i}    T.dual_copy(
{i}        zq,
{i}        cb[{bb}, {bc}, {bg}, z * 2 * zh : (z + 1) * 2 * zh, BL : 2 * BL],
{i}    )
"""


def band1_body(bb, bc, bg, cl, bl0, bl1):
    """Straight-line band-1 body (loads already hoisted)."""
    i = " " * 20
    return f"""{i}T.copy({cl}, x0)
{i}T.copy({bl0}, y0)
{i}T.gemm(x0, y0, a1, transpose_B=True, clear_accum=True)
{i}T.copy(a1, cb[{bb}, {bc}, {bg}, BL : 2 * BL, 0:BL])
{i}T.copy({cl}[0:SB, :], x1)
{i}T.copy({bl1}[0:SB, :], y1)
{i}T.gemm(x1, y1, b0, transpose_B=True, clear_accum=True)
{i}T.dual_copy(b0, cvh)
{i}_corner_epilogue_simd(cvh, coh, cd, SH, SB, dtype)
{i}T.dual_copy(coh, cb[{bb}, {bc}, {bg}, BL : BL + SB, BL : BL + SB])
{i}T.copy({cl}[SB : 2 * SB, :], x1)
{i}T.copy({bl1}[0:SB, :], y1)
{i}T.gemm(x1, y1, b1, transpose_B=True, clear_accum=True)
{i}T.copy(b1, cb[{bb}, {bc}, {bg}, BL + SB : 2 * BL, BL : BL + SB])
{i}T.copy({cl}[SB : 2 * SB, :], x1)
{i}T.copy({bl1}[SB : 2 * SB, :], y1)
{i}T.gemm(x1, y1, b2, transpose_B=True, clear_accum=True)
{i}T.dual_copy(b2, cvh)
{i}_corner_epilogue_simd(cvh, coh, cd, SH, SB, dtype)
{i}T.dual_copy(coh, cb[{bb}, {bc}, {bg}, BL + SB : 2 * BL, BL + SB : 2 * BL])
{i}with T.SimtVF(threads=128):
{i}    for i, jj in T.Parallel(zh, SB):
{i}        zc[i, jj] = T.cast(T.float32(0.0), dtype)
{i}for z in range(SB // (2 * zh)):
{i}    T.dual_copy(
{i}        zc,
{i}        cb[{bb}, {bc}, {bg},
{i}           BL + z * 2 * zh : BL + (z + 1) * 2 * zh, BL + SB : 2 * BL],
{i}    )
"""


def coords(prefix):
    return f"""                    pid_{prefix} = {{
                        "a": "3 * N3 + j" if prefix == "a" else "j",
                        "b": "j" if prefix == "b" else "j + N24",
                    }}[prefix]
"""


def main():
    src = BASE.read_text(encoding="utf-8")
    if DECL_OLD not in src:
        raise SystemExit("light L1 declaration block not found")
    src = src.replace(DECL_OLD, DECL_NEW, 1)
    start = src.find(START)
    if start < 0:
        raise SystemExit("light branch start not found")
    end = src.find(END, start)
    if end < 0:
        raise SystemExit("half_panel return not found")
    head = """            else:
                j = bid - N3
                if j < B0REST:
                    # ---------- lightA: band0(panel 3*N3+j) then band1(panel j) ----------
                    pid_a = 3 * N3 + j
                    bba = pid_a // (num_chunks * G)
                    cga = pid_a % (num_chunks * G)
                    bca = cga // G
                    bga = cga % G
                    pid_b = j
                    bbb = pid_b // (num_chunks * G)
                    cgb = pid_b % (num_chunks * G)
                    bcb = cgb // G
                    bgb = cgb % G
                    T.copy(C_mat[bba, bca * Q : bca * Q + BL, bga, 0:N], lcl0)
                    T.copy(B_mat[bba, bca * Q : bca * Q + BL, bga, 0:N], lbl0_0)
                    T.copy(C_mat[bbb, bcb * Q + BL : bcb * Q + 2 * BL, bgb, 0:N], lcl1)
                    T.copy(B_mat[bbb, bcb * Q : bcb * Q + BL, bgb, 0:N], lbl1_0)
                    T.copy(B_mat[bbb, bcb * Q + BL : bcb * Q + 2 * BL, bgb, 0:N], lbl1_1)
                    # task 0: band0 of panel a
"""
    body_a0 = band0_body("bba", "bca", "bga", "lcl0", "lbl0_0")
    mid = """                    # task 1: band1 of panel b
"""
    body_a1 = band1_body("bbb", "bcb", "bgb", "lcl1", "lbl1_0", "lbl1_1")
    mid2 = """                else:
                    # ---------- lightB: band1(panel j) then band1(panel j+N24) ----------
                    pid_a = j
                    bba = pid_a // (num_chunks * G)
                    cga = pid_a % (num_chunks * G)
                    bca = cga // G
                    bga = cga % G
                    pid_b = j + N24
                    bbb = pid_b // (num_chunks * G)
                    cgb = pid_b % (num_chunks * G)
                    bcb = cgb // G
                    bgb = cgb % G
                    T.copy(C_mat[bba, bca * Q + BL : bca * Q + 2 * BL, bga, 0:N], lcl0)
                    T.copy(B_mat[bba, bca * Q : bca * Q + BL, bga, 0:N], lbl0_0)
                    T.copy(B_mat[bba, bca * Q + BL : bca * Q + 2 * BL, bga, 0:N], lbl0_1)
                    T.copy(C_mat[bbb, bcb * Q + BL : bcb * Q + 2 * BL, bgb, 0:N], lcl1)
                    T.copy(B_mat[bbb, bcb * Q : bcb * Q + BL, bgb, 0:N], lbl1_0)
                    T.copy(B_mat[bbb, bcb * Q + BL : bcb * Q + 2 * BL, bgb, 0:N], lbl1_1)
                    # task 0: band1 of panel a
"""
    body_b0 = band1_body("bba", "bca", "bga", "lcl0", "lbl0_0", "lbl0_1")
    mid3 = """                    # task 1: band1 of panel b
"""
    body_b1 = band1_body("bbb", "bcb", "bgb", "lcl1", "lbl1_0", "lbl1_1")
    new_branch = head + body_a0 + mid + body_a1 + mid2 + body_b0 + mid3 + body_b1
    out = src[:start] + new_branch + src[end:]
    OUT.write_text(out, encoding="utf-8")
    print(f"wrote {OUT.name}")


if __name__ == "__main__":
    main()
