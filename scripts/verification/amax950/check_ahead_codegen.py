"""Check the R46 issue and consume order in the ASC emitted for A5."""
import hashlib
import re

import tilelang
from tvm import transform

import ahead


if __name__ == "__main__":
    for arm, rows, dtype, reads, size in (
        ("ahead", 64, "bfloat16", 2, 65536),
        ("split", 64, "bfloat16", 4, 32768),
        ("ahead", 128, "float16", 4, 32768),
        ("split", 128, "float16", 4, 16384),
    ):
        config = {"tl.enable_fast_math": False, **ahead.ahead_config()}
        with tilelang.tvm.target.Target("ascend"), transform.PassContext(opt_level=3, config=config):
            func = ahead.make(rows, 2097152 // rows, dtype, arm)
            src = tilelang.lower(func, target="ascend").kernel_source
        body = src.split('extern "C" __global__')[-1]
        ops = [s.strip() for s in body.splitlines() if re.search(r"asc_(copy|sync)|_simd_vf_", s)]
        expected = []
        for i in range(reads):
            expected.extend([r"asc_copy_gm2ub_align\(.*?, 1, %d, 0, 0, 0, .*" % size,
                             rf"asc_sync_notify\(PIPE_MTE2, PIPE_V, static_cast<event_t>\({i}\)\);"])
        for i in range(reads):
            expected.extend([rf"asc_sync_wait\(PIPE_MTE2, PIPE_V, static_cast<event_t>\({i}\)\);",
                             rf"\w+_simd_vf_{i}\(.*"])
        if reads == 4:
            expected.append(r"\w+_simd_vf_4\(.*")
        expected.extend([rf"asc_sync_{op}\(PIPE_V, PIPE_MTE3, static_cast<event_t>\(0\)\);"
                         for op in ("notify", "wait")])
        expected.append(r"asc_copy_ub2gm_align\(.*")
        for line, pattern in zip(ops, expected, strict=True):
            if not re.fullmatch(pattern, line):
                raise ValueError((arm, rows, line, pattern))
        print(arm, rows, reads, size, hashlib.sha256(src.encode()).hexdigest())
