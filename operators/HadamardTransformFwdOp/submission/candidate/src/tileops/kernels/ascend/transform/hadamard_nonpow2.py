"""Single-launch fused non-power-of-two Hadamard kernel (base=20, m=128).

Two Cube stages run on chip with the intermediate kept in L1/L0/UB:

* Stage 1 computes ``C1[k, (r, a)] = sum_l W[k, l] * X[(r, a), l]`` with
  ``W = H_m * scale`` for a tile of ``tile_r`` original rows (``tile_r*base``
  rows of width ``m``).  The GEMM uses ``transpose_B=True`` so the row-major
  input tile is consumed directly and the output is already transposed into
  the layout needed by Stage 2: rows are the frequency index ``k`` and the
  columns are the original-row/base index ``(r, a)``.
* AIVs convert the fp32 accumulator to the storage dtype in UB, and dual-copy
  it back to L1 as the Stage-2 right operand.
* Stage 2 multiplies a block-diagonal base-mixing matrix (one ``base x base``
  block per original row, ``tile_r*base`` square) with the converted tile.
  The resulting accumulator rows are ordered ``(r, c)`` and columns ``k``,
  which is exactly the contiguous output tile layout, so the result is stored
  directly from L0C to GM without a transpose.

Two independent buffer slots are alternated inside each loop pair: both Stage-1
GEMMs are issued before either Stage-2 GEMM waits for its AIV cast, so the
Cube runs Stage 1 of tile B while the AIVs cast tile A, and the Cube runs
Stage 2 of tile A while the AIVs cast tile B.
"""

import tilelang
import tilelang.ascend.language as T


def build_nonpow2(
    rows: int,
    base: int = 20,
    m: int = 128,
    dtype: str = "bfloat16",
    tile_r: int = 4,
):
    if base != 20 or m != 128:
        raise ValueError(f"fused nonpow2 kernel supports base=20,m=128, got {base},{m}")
    if rows % tile_r:
        raise ValueError(f"rows={rows} must be divisible by tile_r={tile_r}")
    total_rows = rows * base
    tile_rows = tile_r * base  # 80 for tile_r=4: multiple of 16
    if tile_rows % 16:
        raise ValueError("tile_rows must be a multiple of 16")
    total_tiles = rows // tile_r
    try:
        from tilelang.carver.arch.driver import get_num_cube_cores

        grid = min(total_tiles, int(get_num_cube_cores() or 28))
    except Exception:
        grid = min(total_tiles, 28)
    iters = (total_tiles + grid - 1) // grid
    full_steps = total_tiles // grid  # steps executed by every block
    pair_steps = full_steps - (full_steps & 1)
    pair_count = pair_steps // 2
    tail_start = pair_steps
    half_m = m // 2  # 64 rows per AIV in the transposed Stage-1 layout

    @T.prim_func
    def main(
        X: T.Tensor((total_rows, m), dtype),
        W: T.Tensor((m, m), dtype),
        WB: T.Tensor((tile_rows, tile_rows), dtype),
        O: T.Tensor((total_rows, m), dtype),
    ):
        with T.MixedKernel(grid, sids=2) as (bx, sid):
            w_l1 = T.alloc_l1((m, m), dtype)
            wb_l1 = T.alloc_l1((tile_rows, tile_rows), dtype)
            xa_l1 = T.alloc_l1((tile_rows, m), dtype)
            xb_l1 = T.alloc_l1((tile_rows, m), dtype)
            b2a_l1 = T.alloc_l1((m, tile_rows), dtype)
            b2b_l1 = T.alloc_l1((m, tile_rows), dtype)
            w_l0a = T.alloc_l0a((m, m), dtype)
            wb_l0a = T.alloc_l0a((tile_rows, tile_rows), dtype)
            x_l0b = T.alloc_l0b((tile_rows, m), dtype)
            b2_l0b = T.alloc_l0b((m, tile_rows), dtype)
            c1a_l0c = T.alloc_l0c((m, tile_rows), "float32")
            c1b_l0c = T.alloc_l0c((m, tile_rows), "float32")
            c2a_l0c = T.alloc_l0c((tile_rows, m), "float32")
            c2b_l0c = T.alloc_l0c((tile_rows, m), "float32")
            c1a_ub = T.alloc_shared((half_m, tile_rows), "float32")
            c1b_ub = T.alloc_shared((half_m, tile_rows), "float32")
            c1a_bf16 = T.alloc_shared((half_m, tile_rows), dtype)
            c1b_bf16 = T.alloc_shared((half_m, tile_rows), dtype)

            T.copy(W[0:m, 0:m], w_l1)
            T.copy(w_l1, w_l0a)
            T.copy(WB[0:tile_rows, 0:tile_rows], wb_l1)
            T.copy(wb_l1, wb_l0a)

            for pair in T.serial(pair_count):
                step_a = pair * 2
                step_b = step_a + 1
                tile_a = step_a * grid + bx
                tile_b = step_b * grid + bx
                row_a = tile_a * tile_rows
                row_b = tile_b * tile_rows

                # Stage 1 for tile A.
                T.copy(X[row_a : row_a + tile_rows, 0:m], xa_l1)
                T.copy(xa_l1, x_l0b)
                T.gemm(w_l0a, x_l0b, c1a_l0c, transpose_B=True, clear_accum=True)
                T.dual_copy(c1a_l0c, c1a_ub)

                # Stage 1 for tile B, issued before Stage 2 A waits on AIV.
                T.copy(X[row_b : row_b + tile_rows, 0:m], xb_l1)
                T.copy(xb_l1, x_l0b)
                T.gemm(w_l0a, x_l0b, c1b_l0c, transpose_B=True, clear_accum=True)
                T.dual_copy(c1b_l0c, c1b_ub)

                # AIV cast for tile A.
                with T.SimdVF():
                    full = T.simd.pset(32, "PAT_ALL")
                    mask16 = T.simd.pset(32, "PAT_VL16")
                    for r in T.serial(half_m):
                        vf0 = T.simd.vld(c1a_ub[r, 0])
                        vh0 = T.simd.vcvt(vf0, dtype, full, round="ROUND_R", sat=False, part=0)
                        T.simd.vsts(c1a_bf16[r, 0], vh0, full, dist="PK_B32", extent=64)
                        vf1 = T.simd.vld(c1a_ub[r, 64])
                        vh1 = T.simd.vcvt(vf1, dtype, mask16, round="ROUND_R", sat=False, part=0)
                        T.simd.vsts(c1a_bf16[r, 64], vh1, mask16, dist="PK_B32", extent=16)
                T.dual_copy(c1a_bf16, b2a_l1)
                T.copy(b2a_l1, b2_l0b)
                T.gemm(wb_l0a, b2_l0b, c2a_l0c, transpose_B=True, clear_accum=True)
                T.copy(c2a_l0c, O[row_a : row_a + tile_rows, 0:m], l2_cache_ctrl="NORMAL_RED")

                # AIV cast for tile B (overlaps Stage 2 A on the Cube).
                with T.SimdVF():
                    full = T.simd.pset(32, "PAT_ALL")
                    mask16 = T.simd.pset(32, "PAT_VL16")
                    for r in T.serial(half_m):
                        vf0 = T.simd.vld(c1b_ub[r, 0])
                        vh0 = T.simd.vcvt(vf0, dtype, full, round="ROUND_R", sat=False, part=0)
                        T.simd.vsts(c1b_bf16[r, 0], vh0, full, dist="PK_B32", extent=64)
                        vf1 = T.simd.vld(c1b_ub[r, 64])
                        vh1 = T.simd.vcvt(vf1, dtype, mask16, round="ROUND_R", sat=False, part=0)
                        T.simd.vsts(c1b_bf16[r, 64], vh1, mask16, dist="PK_B32", extent=16)
                T.dual_copy(c1b_bf16, b2b_l1)
                T.copy(b2b_l1, b2_l0b)
                T.gemm(wb_l0a, b2_l0b, c2b_l0c, transpose_B=True, clear_accum=True)
                T.copy(c2b_l0c, O[row_b : row_b + tile_rows, 0:m], l2_cache_ctrl="NORMAL_RED")

            for step in T.serial(tail_start, iters):
                tile = step * grid + bx
                if tile < total_tiles:
                    row0 = tile * tile_rows
                    T.copy(X[row0 : row0 + tile_rows, 0:m], xa_l1)
                    T.copy(xa_l1, x_l0b)
                    T.gemm(w_l0a, x_l0b, c1a_l0c, transpose_B=True, clear_accum=True)
                    T.dual_copy(c1a_l0c, c1a_ub)
                    with T.SimdVF():
                        full = T.simd.pset(32, "PAT_ALL")
                        mask16 = T.simd.pset(32, "PAT_VL16")
                        for r in T.serial(half_m):
                            vf0 = T.simd.vld(c1a_ub[r, 0])
                            vh0 = T.simd.vcvt(vf0, dtype, full, round="ROUND_R", sat=False, part=0)
                            T.simd.vsts(c1a_bf16[r, 0], vh0, full, dist="PK_B32", extent=64)
                            vf1 = T.simd.vld(c1a_ub[r, 64])
                            vh1 = T.simd.vcvt(vf1, dtype, mask16, round="ROUND_R", sat=False, part=0)
                            T.simd.vsts(c1a_bf16[r, 64], vh1, mask16, dist="PK_B32", extent=16)
                    T.dual_copy(c1a_bf16, b2a_l1)
                    T.copy(b2a_l1, b2_l0b)
                    T.gemm(wb_l0a, b2_l0b, c2a_l0c, transpose_B=True, clear_accum=True)
                    T.copy(c2a_l0c, O[row0 : row0 + tile_rows, 0:m], l2_cache_ctrl="NORMAL_RED")

    return tilelang.compile(main, target="ascend", out_idx=[])
