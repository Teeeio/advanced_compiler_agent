"""TileLang 0.1.15 / A5 offline check. Only the indicated L2 mode may change."""
import re

import tilelang
from tvm import transform

import cache_policy
import small
import stream
import writeback


def lower(func):
    with tilelang.tvm.target.Target("ascend"), transform.PassContext(
        opt_level=3, config={"tl.enable_fast_math": False}
    ):
        code = tilelang.lower(func, target="ascend").kernel_source
    return re.sub(r"(hidden|planes)_kernel", "main_kernel", code)


if __name__ == "__main__":
    modes = {"keep": ("load", 4), "prefetch": ("load", 3), "writehint": ("store", 8)}
    for rows, cols, dtype, ref, tag in [
        (64, 32768, "bfloat16", writeback, "overlap"),
        (128, 16384, "float16", stream, "stream"),
        (2048, 4096, "float16", small, "compact"),
        (2048, 4096, "bfloat16", small, "compact"),
    ]:
        baseline = lower(ref.make(rows, cols, dtype, tag))
        for arm, (mode, value) in modes.items():
            if arm == "writehint" and rows == 2048:
                continue
            code = lower(cache_policy.make(rows, cols, dtype, arm))
            hint = f"asc_{mode}_l2_cache_mode>"
            if baseline.count(hint + "(0)") != 1 or code != baseline.replace(hint + "(0)", f"{hint}({value})"):
                raise ValueError(f"unexpected ASC change: {rows}, {dtype}, {arm}")
            print(rows, dtype, arm, mode, value)
