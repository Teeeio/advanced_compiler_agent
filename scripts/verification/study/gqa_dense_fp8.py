"""GQADenseFwdOp。原始 E4M3FN prefill，Q/K/V 分别按 KV 头缩放。"""
if __package__:
    from .gqa_varlen_fp8 import attend, check, decode, draw, reference, variants
else:
    from gqa_varlen_fp8 import attend, check, decode, draw, reference, variants


OP = "GQADenseFwdOp"
CASES = {
    "prefill-scaled-float8_e4m3fn": dict(
        shape=[1, 256, 8, 128], other_shape=[1, 1792, 2, 128],
        dtype="float8_e4m3fn", out_dtype="float16", backend="torch",
    ),
}


def inputs(case, seed):
    import torch

    args = draw(CASES[case], 1, seed)
    q, k, v, sq, sk, sv = args
    groups = q.shape[2] // k.shape[2]
    x, key, value = ((t[0].half().float() * scale[0, :, None]).half()
                     for t, scale in ((q, sq.repeat_interleave(groups, 1)), (k, sk), (v, sv)))
    return args, reference(x, key, value, torch.float16)[None]


def build(case, variant):
    import torch

    if variant not in variants(case):
        raise ValueError(variant)
    cfg = CASES[case]
    _, n, h, _ = cfg["shape"]
    _, length, hk, _ = cfg["other_shape"]

    def run(q, k, v, sq, sk, sv):
        # 所有有限 E4M3FN 值都可由 FP16 精确表示，缩放后按原参考舍入一次。
        x, key, value = ((decode(t)[0] * scale[0, :, None]).half().float()
                         for t, scale in ((q, sq.repeat_interleave(h // hk, 1)), (k, sk), (v, sv)))
        pos = torch.arange(length - n, length, device=q.device, dtype=torch.int32)
        return attend(x, key, value, pos, variant, torch.float16)[None]

    return run
