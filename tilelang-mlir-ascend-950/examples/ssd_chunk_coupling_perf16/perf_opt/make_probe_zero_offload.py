"""Generate perf16 zero-offload variants from the frozen deployed baseline.

Usage:
  python make_probe_zero_offload.py --zh 8  --out offload_zh8.py
  python make_probe_zero_offload.py --zh 16 --out offload_zh16.py

Structure:
  * grid 16->28 for panels in [12, 27];
  * bid < panels: the row-panel body minus the three strictly-upper zero loops
    (the 128x128 quadrant + two 64x64 (0,1) sub-tiles).  The upper-half zeros
    inside the four masked corner tiles stay in the main block epilogue
    (``_corner_epilogue_simd`` is untouched);
  * bid >= panels: helper blocks write only the zero regions, round-robin over
    3*panels regions, using ``zh``-row zero buffers;
  * dispatch gate lives in ``_ssd_chunk_coupling_kernel_row_panel`` so the
    persistent / half_panel factories stay byte-identical.
"""
import argparse
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE / "deployed_baseline.py"

ANCHOR = "@functools.lru_cache(maxsize=32)\ndef _ssd_chunk_coupling_kernel_row_panel(batch, num_chunks, n_groups, chunk_len, d_state, dtype):\n"

ZERO_OLD = "TUNED_ZERO_SLICE = 8         # rows of the UB zero buffer used for upper tiles\n"
ZERO_NEW = (
    "TUNED_ZERO_SLICE = 8         # rows of the UB zero buffer used for upper tiles\n"
    "TUNED_OFFLOAD_MIN_PANELS = 12   # perf16 zero-offload gate lower bound\n"
    "TUNED_OFFLOAD_MAX_PANELS = 27   # perf16 zero-offload gate upper bound (28-panels >= 1 helper)\n"
)

ROUTE_OLD = """    Q, N, G = chunk_len, d_state, n_groups
    S = num_chunks * Q
    grid = batch * num_chunks * n_groups
"""

ROUTE_NEW = """    panels_route = batch * num_chunks * n_groups
    if TUNED_OFFLOAD_MIN_PANELS <= panels_route <= TUNED_OFFLOAD_MAX_PANELS:
        return _ssd_chunk_coupling_kernel_row_offload(
            batch, num_chunks, n_groups, chunk_len, d_state, dtype
        )

    Q, N, G = chunk_len, d_state, n_groups
    S = num_chunks * Q
    grid = batch * num_chunks * n_groups
"""

ZERO_BLOCK_A = """            # (0,1) 64x64 strictly upper -> exact zeros
            with T.SimtVF(threads=128):
                for i, j in T.Parallel(zh, SB):
                    zc[i, j] = T.cast(T.float32(0.0), dtype)
            for z in range(SB // (2 * zh)):
                T.dual_copy(zc, cb[bb, bc, bg, z * 2 * zh : (z + 1) * 2 * zh, SB : 2 * SB])
"""

ZERO_BLOCK_B = """            with T.SimtVF(threads=128):
                for i, j in T.Parallel(zh, SB):
                    zc[i, j] = T.cast(T.float32(0.0), dtype)
            for z in range(SB // (2 * zh)):
                T.dual_copy(
                    zc, cb[bb, bc, bg, BL + z * 2 * zh : BL + (z + 1) * 2 * zh, BL + SB : 2 * BL]
                )
"""

ZERO_BLOCK_C = """            # ================= tile (0, 1): strictly upper 128 -> zeros ==
            with T.SimtVF(threads=128):
                for i, j in T.Parallel(zh, BL):
                    zq[i, j] = T.cast(T.float32(0.0), dtype)
            for z in range(BL // (2 * zh)):
                T.dual_copy(zq, cb[bb, bc, bg, z * 2 * zh : (z + 1) * 2 * zh, BL : 2 * BL])
"""

ALLOC_START = "            cl1a = T.alloc_l1((BL, N), dtype)\n"
ALLOC_END = "            zc = T.alloc_shared((zh, SB), dtype)\n"


def extract_parts(src):
    fn_start = src.index(ANCHOR)
    ret_marker = '    return tilelang.compile(main, target="ascend", out_idx=-1)'
    fn_ret = src.index(ret_marker, fn_start)
    frag = src[fn_start:fn_ret]
    kern = "        with T.Kernel(grid) as bid:\n"
    kpos = frag.index(kern) + len(kern)
    body = frag[kpos:]

    # allocations block
    apos = body.index(ALLOC_START)
    aend = body.index(ALLOC_END, apos) + len(ALLOC_END)
    alloc = body[apos:aend]
    rest = body[:apos] + body[aend:]

    # drop the three zero write blocks from the main body
    for blk in (ZERO_BLOCK_A, ZERO_BLOCK_B, ZERO_BLOCK_C):
        if blk not in rest:
            raise SystemExit("zero block not found in baseline:\n" + blk[:120])
        rest = rest.replace(blk, "", 1)

    # remove the leftover blank line before the end of function body artifacts
    return alloc, rest


def factory_text(zh, alloc, main_body):
    # main_body is at 12-space indentation inside `with T.Kernel(grid) as bid:`.
    # New factory wraps it inside `if bid < panels:` at 12 spaces -> body 16.
    indented = []
    for line in main_body.rstrip("\n").split("\n"):
        if line.strip():
            indented.append("    " + line)
        else:
            indented.append("")
    body16 = "\n".join(indented)
    lines = [
        "@functools.lru_cache(maxsize=32)",
        "def _ssd_chunk_coupling_kernel_row_offload(batch, num_chunks, n_groups, chunk_len,",
        "                                           d_state, dtype):",
        '    """perf16 zero-offload: grid=28, panels in [12, 27].',
        "",
        "    bid < panels: row-panel body minus the three strictly-upper zero regions.",
        "    bid >= panels: helpers write those zero regions (round-robin, zh rows).",
        "    Corner-epilogue masked zeros stay in the main block.",
        '    """',
        "    BL, _ = _tile_shape(chunk_len, d_state)",
        "    if chunk_len // BL != 2:",
        "        return _ssd_chunk_coupling_kernel_v3(",
        "            batch, num_chunks, n_groups, chunk_len, d_state, dtype",
        "        )",
        "    Q, N, G = chunk_len, d_state, n_groups",
        "    S = num_chunks * Q",
        "    panels = batch * num_chunks * n_groups",
        "    nb = 28",
        "    nh = nb - panels",
        "    assert TUNED_OFFLOAD_MIN_PANELS <= panels <= TUNED_OFFLOAD_MAX_PANELS, panels",
        "    assert nh >= 1, (panels, nh)",
        "    c_shape = (batch, S, G, N)",
        "    cb_shape = (batch, num_chunks, G, Q, Q)",
        "    SB = BL // 2        # 64: sub-tile edge",
        "    SH = SB // 2        # 32 rows per AIV for a 64x64 sub-tile",
        f"    zh = {zh}  # zero-offload helper zero-slice",
        "",
        "    @T.prim_func",
        "    def main(",
        "        C_mat: T.Tensor(c_shape, dtype),",
        "        B_mat: T.Tensor(c_shape, dtype),",
        "        cb: T.Tensor(cb_shape, dtype),",
        "    ):",
        "        with T.Kernel(nb) as bid:",
    ]
    lines.extend(alloc.rstrip("\n").split("\n"))
    lines.append("")
    lines.append("            if bid < panels:")
    lines.extend(body16.split("\n"))
    lines.extend([
        "            else:",
        "                h = bid - panels",
        "                ntasks = T.max(T.ceildiv(3 * panels - h, nh), 0)",
        "                with T.SimtVF(threads=128):",
        "                    for i, j in T.Parallel(zh, SB):",
        "                        zc[i, j] = T.cast(T.float32(0.0), dtype)",
        "                with T.SimtVF(threads=128):",
        "                    for i, j in T.Parallel(zh, BL):",
        "                        zq[i, j] = T.cast(T.float32(0.0), dtype)",
        "                for k in T.serial(ntasks):",
        "                    t = h + k * nh",
        "                    pid = t // 3",
        "                    reg = t % 3",
        "                    bb = pid // (num_chunks * G)",
        "                    cg = pid % (num_chunks * G)",
        "                    bc = cg // G",
        "                    bg = cg % G",
        "                    if reg == 0:",
        "                        for z in range(SB // (2 * zh)):",
        "                            T.dual_copy(",
        "                                zc,",
        "                                cb[bb, bc, bg, z * 2 * zh : (z + 1) * 2 * zh, SB : 2 * SB],",
        "                            )",
        "                    if reg == 1:",
        "                        for z in range(SB // (2 * zh)):",
        "                            T.dual_copy(",
        "                                zc,",
        "                                cb[bb, bc, bg,",
        "                                   BL + z * 2 * zh : BL + (z + 1) * 2 * zh,",
        "                                   BL + SB : 2 * BL],",
        "                            )",
        "                    if reg == 2:",
        "                        for z in range(BL // (2 * zh)):",
        "                            T.dual_copy(",
        "                                zq,",
        "                                cb[bb, bc, bg, z * 2 * zh : (z + 1) * 2 * zh, BL : 2 * BL],",
        "                            )",
        "",
        '    return tilelang.compile(main, target="ascend", out_idx=-1)',
        "",
        "",
    ])
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zh", type=int, required=True, choices=(8, 16))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    src = BASE.read_text(encoding="utf-8")
    if ZERO_OLD not in src:
        raise SystemExit("TUNED_ZERO_SLICE line not found")
    if ROUTE_OLD not in src:
        raise SystemExit("row_panel route block not found")
    if ANCHOR not in src:
        raise SystemExit("row_panel factory anchor not found")
    alloc, main_body = extract_parts(src)

    src = src.replace(ZERO_OLD, ZERO_NEW, 1)
    src = src.replace(ROUTE_OLD, ROUTE_NEW, 1)
    factory = factory_text(args.zh, alloc, main_body)
    src = src.replace(ANCHOR, factory + ANCHOR, 1)

    out = HERE / args.out
    out.write_text(src, encoding="utf-8")
    print(f"wrote {out.name} (zh={args.zh})")


if __name__ == "__main__":
    main()
