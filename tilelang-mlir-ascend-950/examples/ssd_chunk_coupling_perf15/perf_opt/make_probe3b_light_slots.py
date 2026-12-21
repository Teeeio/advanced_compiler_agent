"""Generate probe3b: 2p7b light-block per-task L1 slots WITHOUT static body duplication.

The static two-branch expansion (probe3) exceeded the cross-core flag slot budget.
This variant keeps the light loop and its single band0 / band1 static bodies
(same cross-core sync sites as the baseline) but:
  * replaces the 4 shared light L1 buffers with 3 double-slot buffers
    (lcl / lb0 / lb1, each 2*BL rows -> 192 KB; total L1 384 KB <= 512 KB);
  * hoists both light tasks' GM->L1 loads before the loop, each into its own slot
    (task 0 -> slot 0, task 1 -> slot 1);
  * the loop reads its slot via a dynamic row offset (w * BL).
"""
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE / "deployed_baseline.py"
OUT = HERE / "probe3b_half_lightslots.py"

DECL_OLD = """            # light-block loop buffers (unchanged layout)
            cl1a = T.alloc_l1((BL, N), dtype)
            cl1b = T.alloc_l1((BL, N), dtype)
            bl1a = T.alloc_l1((BL, N), dtype)
            bl1b = T.alloc_l1((BL, N), dtype)
"""

DECL_NEW = """            # light-block per-task L1 slots (probe3b: flat double-slot)
            lcl = T.alloc_l1((2 * BL, N), dtype)
            lb0 = T.alloc_l1((2 * BL, N), dtype)
            lb1 = T.alloc_l1((2 * BL, N), dtype)
"""

START = """            else:
                j = bid - N3
"""

END = "    return tilelang.compile(main, target=\"ascend\", out_idx=-1)"


def new_branch():
    k = " " * 24   # inside `if r == 0:` / `else:` body
    # band0 body (only runs for lightA task0 -> slot 0)
    band0 = f"""{k}T.copy(lcl[0:SB, :], x1)
{k}T.copy(lb0[0:SB, :], y1)
{k}T.gemm(x1, y1, b0, transpose_B=True, clear_accum=True)
{k}T.dual_copy(b0, cvh)
{k}_corner_epilogue_simd(cvh, coh, cd, SH, SB, dtype)
{k}T.dual_copy(coh, cb[bb, bc, bg, 0:SB, 0:SB])
{k}T.copy(lcl[SB : 2 * SB, :], x1)
{k}T.copy(lb0[0:SB, :], y1)
{k}T.gemm(x1, y1, b1, transpose_B=True, clear_accum=True)
{k}T.copy(b1, cb[bb, bc, bg, SB : 2 * SB, 0:SB])
{k}T.copy(lcl[SB : 2 * SB, :], x1)
{k}T.copy(lb0[SB : 2 * SB, :], y1)
{k}T.gemm(x1, y1, b2, transpose_B=True, clear_accum=True)
{k}T.dual_copy(b2, cvh)
{k}_corner_epilogue_simd(cvh, coh, cd, SH, SB, dtype)
{k}T.dual_copy(coh, cb[bb, bc, bg, SB : 2 * SB, SB : 2 * SB])
{k}with T.SimtVF(threads=128):
{k}    for i, jj in T.Parallel(zh, SB):
{k}        zc[i, jj] = T.cast(T.float32(0.0), dtype)
{k}for z in range(SB // (2 * zh)):
{k}    T.dual_copy(
{k}        zc,
{k}        cb[bb, bc, bg, z * 2 * zh : (z + 1) * 2 * zh, SB : 2 * SB],
{k}    )
{k}with T.SimtVF(threads=128):
{k}    for i, jj in T.Parallel(zh, BL):
{k}        zq[i, jj] = T.cast(T.float32(0.0), dtype)
{k}for z in range(BL // (2 * zh)):
{k}    T.dual_copy(
{k}        zq,
{k}        cb[bb, bc, bg, z * 2 * zh : (z + 1) * 2 * zh, BL : 2 * BL],
{k}    )
"""
    band1 = f"""{k}T.copy(lcl[w * BL : w * BL + BL, :], x0)
{k}T.copy(lb0[w * BL : w * BL + BL, :], y0)
{k}T.gemm(x0, y0, a1, transpose_B=True, clear_accum=True)
{k}T.copy(a1, cb[bb, bc, bg, BL : 2 * BL, 0:BL])
{k}T.copy(lcl[w * BL : w * BL + SB, :], x1)
{k}T.copy(lb1[w * BL : w * BL + SB, :], y1)
{k}T.gemm(x1, y1, b0, transpose_B=True, clear_accum=True)
{k}T.dual_copy(b0, cvh)
{k}_corner_epilogue_simd(cvh, coh, cd, SH, SB, dtype)
{k}T.dual_copy(coh, cb[bb, bc, bg, BL : BL + SB, BL : BL + SB])
{k}T.copy(lcl[w * BL + SB : w * BL + 2 * SB, :], x1)
{k}T.copy(lb1[w * BL : w * BL + SB, :], y1)
{k}T.gemm(x1, y1, b1, transpose_B=True, clear_accum=True)
{k}T.copy(b1, cb[bb, bc, bg, BL + SB : 2 * BL, BL : BL + SB])
{k}T.copy(lcl[w * BL + SB : w * BL + 2 * SB, :], x1)
{k}T.copy(lb1[w * BL + SB : w * BL + 2 * SB, :], y1)
{k}T.gemm(x1, y1, b2, transpose_B=True, clear_accum=True)
{k}T.dual_copy(b2, cvh)
{k}_corner_epilogue_simd(cvh, coh, cd, SH, SB, dtype)
{k}T.dual_copy(coh, cb[bb, bc, bg, BL + SB : 2 * BL, BL + SB : 2 * BL])
{k}with T.SimtVF(threads=128):
{k}    for i, jj in T.Parallel(zh, SB):
{k}        zc[i, jj] = T.cast(T.float32(0.0), dtype)
{k}for z in range(SB // (2 * zh)):
{k}    T.dual_copy(
{k}        zc,
{k}        cb[bb, bc, bg,
{k}           BL + z * 2 * zh : BL + (z + 1) * 2 * zh, BL + SB : 2 * BL],
{k}    )
"""
    return f"""            else:
                j = bid - N3
                # task 0 (slot 0): band0 for lightA, band1 for lightB
                pid0 = T.if_then_else(j < B0REST, 3 * N3 + j, j)
                bb0 = pid0 // (num_chunks * G)
                cg0 = pid0 % (num_chunks * G)
                bc0 = cg0 // G
                bg0 = cg0 % G
                # task 1 (slot 1): always band1
                pid1 = T.if_then_else(j < B0REST, j, j + N24)
                bb1 = pid1 // (num_chunks * G)
                cg1 = pid1 % (num_chunks * G)
                bc1 = cg1 // G
                bg1 = cg1 % G
                if j < B0REST:
                    T.copy(C_mat[bb0, bc0 * Q : bc0 * Q + BL, bg0, 0:N], lcl[0:BL, :])
                    T.copy(B_mat[bb0, bc0 * Q : bc0 * Q + BL, bg0, 0:N], lb0[0:BL, :])
                else:
                    T.copy(C_mat[bb0, bc0 * Q + BL : bc0 * Q + 2 * BL, bg0, 0:N], lcl[0:BL, :])
                    T.copy(B_mat[bb0, bc0 * Q : bc0 * Q + BL, bg0, 0:N], lb0[0:BL, :])
                    T.copy(B_mat[bb0, bc0 * Q + BL : bc0 * Q + 2 * BL, bg0, 0:N], lb1[0:BL, :])
                T.copy(C_mat[bb1, bc1 * Q + BL : bc1 * Q + 2 * BL, bg1, 0:N], lcl[BL : 2 * BL, :])
                T.copy(B_mat[bb1, bc1 * Q : bc1 * Q + BL, bg1, 0:N], lb0[BL : 2 * BL, :])
                T.copy(B_mat[bb1, bc1 * Q + BL : bc1 * Q + 2 * BL, bg1, 0:N], lb1[BL : 2 * BL, :])
                for w in T.serial(2):
                    pid_l = T.if_then_else(w == 0, pid0, pid1)
                    r = T.if_then_else(w == 0, T.if_then_else(j < B0REST, 0, 1), 1)
                    bb = pid_l // (num_chunks * G)
                    cg = pid_l % (num_chunks * G)
                    bc = cg // G
                    bg = cg % G
                    if r == 0:
                        # ======== band 0: output rows / cols [0, BL) ===========
{band0}                    else:
                        # ======== band 1: output rows / cols [BL, 2*BL) =========
{band1}"""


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
    out = src[:start] + new_branch() + "\n" + src[end:]
    OUT.write_text(out, encoding="utf-8")
    print(f"wrote {OUT.name}")


if __name__ == "__main__":
    main()
