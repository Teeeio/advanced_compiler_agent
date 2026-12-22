"""910B2C 框架对照。transform.yaml 的 7 个 HadamardTransformFwdOp 用例。"""
import math
from functools import cache

OP = "HadamardTransformFwdOp"
CASES = {
    f"{label}-{dtype}": dict(shape=shape, dtype=dtype, base_order=base, backend="torch")
    for label, shape, base, dtypes in (
        ("llama-8b-prefill", [4096, 4096], 1, ("float16", "bfloat16")),
        ("llama-8b-decode", [64, 4096], 1, ("bfloat16",)),
        ("llama-70b-prefill", [4096, 8192], 1, ("bfloat16",)),
        ("llama-70b-decode", [64, 8192], 1, ("bfloat16",)),
        ("llama3-head-dim", [262144, 128], 1, ("bfloat16",)),
        ("non-pow2-order20", [2048, 2560], 20, ("bfloat16",)),
    )
    for dtype in dtypes
}

# tileops/kernels/transform/call_spec.py 的 HADAMARD_BASES[20]，行序和符号均有意义。
BASE20 = (
    "+-----++++--++--+--+", "-+---+-+++---+++-+--", "--+--++-+++---+-+-+-",
    "---+-+++-+++-----+-+", "----+++++--++--+--+-", "+----+----+-++---++-",
    "-+----+----+-++---++", "--+----+--+-+-++---+", "---+----+-++-+-++---",
    "----+----+-++-+-++--", "++--+-+--++----+----", "+++--+-+---+----+---",
    "-+++--+-+---+----+--", "--+++--+-+---+----+-", "+--+++--+-----+----+",
    "+-++-++--+-+++++----", "-+-+++++--+-+++-+---", "+-+-+-+++-++-++--+--",
    "++-+---++++++-+---+-", "-++-++--++++++-----+",
)


@cache
def _matrix(order, device):
    """与输入无关的固定算子系数。只缓存各设备的 B20 和 Sylvester 小矩阵。"""
    import torch

    if order == 20:
        signs = [[1 if s == "+" else -1 for s in row] for row in BASE20]
    else:
        signs = [[(-1) ** (i & j).bit_count() for j in range(order)] for i in range(order)]
    return torch.tensor(signs, device=device, dtype=torch.float32)


def inputs(case, seed):
    import torch

    cfg = CASES[case]
    rng = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn(cfg["shape"], dtype=getattr(torch, cfg["dtype"]), device="cpu", generator=rng)
    # workloads.transform.HadamardTransformWorkload.ref_program
    n, base = x.shape[-1], cfg["base_order"]
    m = n // base
    v = x.float().reshape(-1, base, m)
    h = 1
    while h < m:
        pairs = v.reshape(-1, base, m // (2 * h), 2, h)
        a, b = pairs[..., 0, :], pairs[..., 1, :]
        v = torch.stack([a + b, a - b], dim=-2).reshape(-1, base, m)
        h *= 2
    if base > 1:
        v = torch.einsum("rak,ac->rck", v, _matrix(base, x.device))
    return (x,), (v / math.sqrt(n)).reshape_as(x).to(x.dtype)


def variants(case):
    return {
        "torch_butterfly": "每层做 FP32 蝶形加减，阶数 20 时另乘基矩阵",
        "torch_kron_mm": "利用 Kronecker 分解，按 128 列做 FP32 矩阵乘法，再沿分段轴变换",
    }


def build(case, variant):
    import torch

    if variant not in variants(case):
        raise ValueError(variant)
    cfg = CASES[case]
    n, base = cfg["shape"][-1], cfg["base_order"]

    def run(x):
        v = x.float()
        if variant == "torch_butterfly":
            h = 1
            while h < n // base:
                a, b = v.reshape(-1, 2, h).unbind(1)
                v = torch.stack((a + b, a - b), dim=1)
                h *= 2
            segments = base
        else:
            # 所有用例的 n/base 都是 128 的倍数。H_n = H_(n/128) ⊗ H_128。
            v = v.reshape(-1, 128) @ _matrix(128, x.device)
            segments = n // 128
        if segments > 1:
            # 按行向量右乘 B，等价于 B.T 左乘分段后的每一列。
            v = _matrix(segments, x.device).T @ v.reshape(-1, segments, n // segments)
        return (v / math.sqrt(n)).reshape_as(x).to(x.dtype)

    return run


def check(out, expected):
    import torch

    tol = {torch.float16: 1e-3, torch.bfloat16: 1.6e-2}[expected.dtype]
    torch.testing.assert_close(out, expected, rtol=tol, atol=tol)
