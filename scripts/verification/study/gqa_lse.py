"""GQADenseWithLSEFwdOp. Natural log-sum-exp, FP32 [batch, heads, queries]."""
if __package__:
    from . import gqa_dense
else:
    import gqa_dense

OP = "GQADenseWithLSEFwdOp"
CASES = {
    f"{label}-{suffix}": dict(
        shape=[batch, length, heads, 128], other_shape=[batch, length, kv, 128],
        dtype=dtype, backend="torch", softcap=0, rotary=0,
    )
    for label, batch, length, heads, kv, both in (
        ("llama-8b-short", 4, 512, 32, 8, True),
        ("llama-8b-long", 2, 2048, 32, 8, True),
        ("llama-70b-long", 1, 2048, 64, 8, False),
        ("llama-8b-long-mha", 2, 2048, 32, 32, False),
    )
    for suffix, dtype in (("fp16", "float16"), ("bf16", "bfloat16"))
    if both or suffix == "bf16"
}


def inputs(case, seed):
    return gqa_dense.make_inputs(CASES[case], seed, True)


def variants(case):
    return {
        "torch_softmax": "分别计算 FP32 softmax 和 logsumexp，概率乘 V",
        "torch_late_div": "复用最大值和指数行和计算自然对数 LSE，先乘 V 再归一化",
    }


def build(case, variant):
    return gqa_dense.make_kernel(CASES[case], variant, True)


def check(out, expected):
    # GQADenseWithLSECall.verification uses the Q dtype bound for both outputs.
    for value, ref in zip(out, expected, strict=True):
        gqa_dense.check_tensor(value, ref, expected[0].dtype)
