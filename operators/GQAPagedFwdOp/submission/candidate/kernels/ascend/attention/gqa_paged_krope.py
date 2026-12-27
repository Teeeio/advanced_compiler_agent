"""One device pass that rotates the visible rows of a paged K pool (K-RoPE).

The paged-direct attention images read K from the page pool, so rotating K at
the pool rows is a page-table walk: for every logical page of every request
(``page_table[r, slot]``) the ``page_size`` rows sit at cache positions
``slot * page_size + row``; they are copied into UB, rotated in float32 with the
``Cos``/``Sin`` rows of those positions, and written back out into a new pool of
the same shape.  The attention image then reads the rotated pool with the same
page table (and rotates Q in-attention, deleting the eager Q/K rotation of the
old de-page path).

Only the pages a request references are written, and pages are assumed to be
owned by one request (the paged KV-cache layout).  The op layer memoizes the
result on the input tensors (the same construction ``gqa_varlen_qrope`` uses for
its cached K pass), so a repeated call on an unchanged cache skips the pass.

Gate: only imported by ``gqa_paged_rope`` under ``GQAPAGED_ROPE_INKERNEL=1``.
"""

import functools

import tilelang
import tilelang.ascend.language as T
import torch


@functools.lru_cache(maxsize=64)
def _compile_pool_rope(
    batch: int,
    heads_kv: int,
    dim: int,
    dtype: str,
    cos_dtype: str,
    rotary_dim: int,
    layout: str,
    page_size: int,
    width: int,
    cos_len: int,
    num_blocks: int,
):
    half = rotary_dim // 2
    interleaved = layout == "interleaved"
    tail = dim - rotary_dim
    total_kv = T.dynamic("total_kv")
    tasks = batch * width
    steps = T.ceildiv(tasks, num_blocks)
    threads = min(2048, page_size * heads_kv * half)

    @T.prim_func
    def main(
        K: T.Tensor((total_kv, heads_kv, dim), dtype),
        PageTable: T.Tensor((batch, width), "int32"),
        CacheSeqlens: T.Tensor((batch,), "int32"),
        Cos: T.Tensor((cos_len, half), cos_dtype),
        Sin: T.Tensor((cos_len, half), cos_dtype),
        KOut: T.Tensor((total_kv, heads_kv, dim), dtype),
    ):
        with T.Kernel(num_blocks) as bx:
            k_ub = T.alloc_shared((page_size, heads_kv, dim), dtype)
            for step in T.serial(steps):
                task = step * num_blocks + bx
                if task < tasks:
                    req = task // width
                    pslot = task % width
                    base_t = pslot * page_size
                    if base_t < CacheSeqlens[req]:
                        page_id = T.cast(PageTable[req, pslot], "int32")
                        row0 = page_id * page_size
                        T.copy(K[row0 : row0 + page_size, :, :], k_ub)
                        with T.SimtVF(threads=threads):
                            for r, h, j in T.Parallel(page_size, heads_kv, half):
                                pos = T.min(base_t + r, cos_len - 1)
                                cv = T.cast(Cos[pos, j], "float32")
                                sv = T.cast(Sin[pos, j], "float32")
                                i0 = 2 * j if interleaved else j
                                i1 = 2 * j + 1 if interleaved else j + half
                                a = T.cast(k_ub[r, h, i0], "float32")
                                b = T.cast(k_ub[r, h, i1], "float32")
                                k_ub[r, h, i0] = T.cast(a * cv - b * sv, dtype)
                                k_ub[r, h, i1] = T.cast(b * cv + a * sv, dtype)
                            if tail > 0:
                                for r, h, j in T.Parallel(page_size, heads_kv, tail):
                                    k_ub[r, h, rotary_dim + j] = k_ub[r, h, rotary_dim + j]
                        T.copy(k_ub, KOut[row0 : row0 + page_size, :, :])

    return tilelang.compile(main, target="ascend", out_idx=[])


def rotate_k_pool(
    call,
    k_pool: torch.Tensor,
    page_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    rope_cos: torch.Tensor,
    rope_sin: torch.Tensor,
    num_blocks: int,
) -> torch.Tensor:
    """Rotate the referenced rows of *k_pool* into a new pool of the same shape."""
    rotary_dim = call.rotary_dim or call.dim
    fn = _compile_pool_rope(
        call.batch,
        call.heads_kv,
        call.dim,
        str(call.cache_dtype or k_pool.dtype).split(".")[-1],
        str(rope_cos.dtype).split(".")[-1],
        rotary_dim,
        call.rope_layout,
        call.page_size,
        call.max_pages_per_req,
        int(rope_cos.shape[0]),
        num_blocks,
    )
    out = torch.empty_like(k_pool)
    fn(
        k_pool,
        page_table.contiguous(),
        cache_seqlens.contiguous(),
        rope_cos.contiguous(),
        rope_sin.contiguous(),
        out,
    )
    return out
