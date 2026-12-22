"""SSDChunkCouplingFwdOp 框架对照。各分组独立计算 C @ B.T，保留含对角线的下三角。"""

OP = "SSDChunkCouplingFwdOp"
CASES = {
    f"{label}-{dtype}": dict(shape=[b, s, g, 128], dtype=dtype, chunk_len=256, backend="torch")
    for label, b, s, g, dtype in (
        ("mamba2-780m", 1, 4096, 1, "float16"),
        ("mamba2-2p7b", 4, 2048, 1, "bfloat16"),
        ("mamba2-grouped-prefill", 3, 3072, 8, "float16"),
    )
}


def inputs(case, seed):
    import torch

    cfg = CASES[case]
    b, s, g, n = cfg["shape"]
    q = cfg["chunk_len"]
    dtype = getattr(torch, cfg["dtype"])
    rng = torch.Generator(device="cpu").manual_seed(seed)
    args = tuple(torch.randn(b, s, g, n, device="cpu", generator=rng).to(dtype) * 0.1 for _ in range(2))
    # workloads.mamba.ssd_chunk_coupling_fwd_ref
    c_mat, b_mat = (x.reshape(b, s // q, q, g, n).float() for x in args)
    cb = torch.einsum("bcqgn,bcsgn->bcgqs", c_mat, b_mat)
    return args, (cb * torch.ones(q, q, dtype=torch.bool, device="cpu").tril()).to(dtype)


def variants(case):
    return {
        "torch_matmul_tril": "交换分组和位置轴后作 FP32 矩阵乘法并截取下三角",
        "torch_bmm_tril": "合并批次、块和分组后作 FP32 批量矩阵乘法并截取下三角",
    }


def build(case, variant):
    import torch

    if variant not in variants(case):
        raise ValueError(variant)
    b, s, g, n = CASES[case]["shape"]
    q = CASES[case]["chunk_len"]

    def run(c_mat, b_mat):
        left, right = (x.reshape(b, s // q, q, g, n).transpose(2, 3).float() for x in (c_mat, b_mat))
        if variant == "torch_matmul_tril":
            product = left @ right.transpose(-1, -2)
        else:
            product = torch.bmm(left.reshape(-1, q, n), right.reshape(-1, q, n).transpose(1, 2))
            product = product.reshape(b, s // q, g, q, q)
        return product.tril().to(c_mat.dtype)

    return run


def check(out, expected):
    import torch

    torch.testing.assert_close(out, expected, rtol=1e-3, atol=1e-3)
