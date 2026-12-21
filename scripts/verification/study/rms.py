"""910B2C 框架对照。冻结 TileOPs-ascend950 的 norm.yaml 中 34 个交付用例。"""

OP = "RMSNormFwdOp"
_FP32_EPS = 2.0 ** -23
_BOTH = ("float16", "bfloat16")
_BF16 = ("bfloat16",)
_CPU_BLOCK = 1 << 22  # 限制 FP32 参考与逐元素检查的临时内存。
CASES = {}
for label, shape, dtypes in (
    ("llama-8b-prefill", [2048, 4096], _BOTH),
    ("llama-8b-decode", [1, 4096], _BF16),
    ("llama-70b-prefill", [2048, 8192], _BOTH),
    ("llama-70b-decode", [1, 8192], _BF16),
    ("llama-405b-prefill", [2048, 16384], _BOTH),
    ("llama-405b-decode", [1, 16384], _BF16),
    ("llama-13b-prefill", [2048, 5120], _BF16),
    ("qk-norm-head", [4, 2048, 128], _BF16),
    *((f"quack-throughput-{n}", [min(32768, (1 << 31) // n), n], _BOTH)
      for n in (256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144)),
    ("qwen3-8b-qk-norm-decode", [1, 32, 128], _BF16),
):
    large = shape[-1] >= 65536
    for dtype in dtypes:
        CASES[f"{label}-{dtype}"] = dict(
            shape=shape, dtype=dtype, backend="torch", weight=label != "qk-norm-head",
            eps=_FP32_EPS if label in ("llama-13b-prefill", "qk-norm-head") else 1e-6,
            large=large, chunks=4 if large else 1,
        )


def inputs(case, seed):
    import torch

    cfg = CASES[case]
    gen = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.empty(cfg["shape"], dtype=getattr(torch, cfg["dtype"]), device="cpu")
    width = x.shape[-1]
    rows = _CPU_BLOCK // width
    # manifest/workload.py 先采样 FP32 标准正态，再转换到输入 dtype。
    for block in x.view(-1, width).split(rows):
        block.copy_(torch.randn(block.shape, device="cpu", dtype=torch.float32, generator=gen))
    args = (x,)
    weight = None
    if cfg["weight"]:
        w = torch.randn(width, device="cpu", dtype=torch.float32, generator=gen).to(x.dtype)
        args = (x, w)
        weight = w.float()
    expected = torch.empty_like(x)
    for block, dest in zip(x.view(-1, width).split(rows), expected.view(-1, width).split(rows)):
        dest.copy_(torch.nn.functional.rms_norm(block.float(), (width,), weight, cfg["eps"]))
    return args, expected


def variants(case):
    cfg = CASES[case]
    note = "，按行分 4 块，计入结果拷贝" if cfg["large"] else ""
    gamma = "" if cfg["weight"] else "，计入构造全 1 权重"
    return {
        "torch_eager": "框架基线，PyTorch FP32 归约和缩放后转回输入类型" + note,
        "npu_rms_norm": "框架对照，torch_npu.npu_rms_norm 融合计算" + gamma + note,
    }


def build(case, variant):
    import torch

    cfg = CASES[case]
    eps = cfg["eps"]
    if variant == "torch_eager":
        def compute(x, weight=None):
            xf = x.float()  # 输入均为半精度，复用独立的 FP32 临时张量。
            inv = torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)
            xf.mul_(inv)
            if weight is not None:
                xf.mul_(weight.float())
            return xf.to(x.dtype)
    elif variant == "npu_rms_norm":
        import torch_npu

        def compute(x, weight=None):
            if weight is None:
                weight = x.new_ones((x.shape[-1],))
            return torch_npu.npu_rms_norm(x, weight, epsilon=eps)[0]
    else:
        raise ValueError(f"{case}: unknown RMSNorm variant {variant}")

    if not cfg["large"]:
        return compute

    # 2^31 元素的 6 例，两侧均分块，避免整张展开 FP32 临时量。
    def chunked(x, weight):
        out = torch.empty_like(x)
        for src, dest in zip(x.chunk(cfg["chunks"]), out.chunk(cfg["chunks"])):
            value = compute(src, weight)
            if value.dtype != dest.dtype or value.shape != dest.shape:
                raise AssertionError("RMSNorm block shape or dtype mismatch")
            dest.copy_(value)
            del value
        return out

    return chunked


def check(out, expected):
    import torch

    if out.shape != expected.shape or out.dtype != expected.dtype:
        raise AssertionError("RMSNorm shape or dtype mismatch")
    # workloads/norm.py::norm_verification 和 numerics.py::reference_tolerance。
    tol = 1e-2 if expected.dtype == torch.float16 else 1.6e-2
    rows = _CPU_BLOCK // expected.shape[-1]
    for block, ref in zip(out.flatten(0, -2).split(rows), expected.flatten(0, -2).split(rows)):
        torch.testing.assert_close(block, ref, rtol=tol, atol=tol)
