"""SSDChunkStateFwdOp 的 6 个 G=1 规格。TileLang 融合衰减和步长，框架做掩码与批量矩阵乘。"""

OP = "SSDChunkStateFwdOp"
CASES = {
    f"{label}-{dtype}-float32": dict(shape=[b, c * 256, h, 64], dtype=dtype, packed=packed,
                                    chunk_len=256, state_size=128, backend="hybrid")
    for label, b, c, h, packed, dtypes in (
        ("mamba2-780m", 1, 16, 48, False, ("float16", "bfloat16")),
        ("mamba2-2p7b", 4, 8, 80, False, ("bfloat16",)),
        ("mamba2-780m-seq-idx", 1, 16, 48, True, ("float16", "bfloat16")),
        ("mamba2-1p3b", 2, 128, 64, True, ("float16",)),
    )
    for dtype in dtypes
}


def inputs(case, seed):
    import torch

    cfg = CASES[case]
    b, s, h, p = cfg["shape"]
    q, n = cfg["chunk_len"], cfg["state_size"]
    c = s // q
    rng = torch.Generator(device="cpu").manual_seed(seed)
    dtype = getattr(torch, cfg["dtype"])
    # SSDChunkStateFwdCall 先按清单生成输入，再重设步长、衰减及序列标号。
    x = torch.randn(b, s, h, p, generator=rng, device="cpu").to(dtype) * 0.1
    mat = torch.randn(b, s, 1, n, generator=rng, device="cpu").to(dtype) * 0.1
    for _ in range(2):
        torch.randn(b, h, c, q, generator=rng, device="cpu")
    if cfg["packed"]:
        torch.randint(0, 8, (b, s), generator=rng, device="cpu")
        seq = torch.zeros(b, s, dtype=torch.int32, device="cpu")
        seq[:, s // 2:] = 1
    dt = torch.rand(b, h, c, q, generator=rng, device="cpu") * 0.1 + 0.01
    da = -torch.rand(b, h, c, q, generator=rng, device="cpu").cumsum(-1)
    args = (x, mat, dt, da)
    weight = (da[..., -1:] - da).clamp_max(0.0).exp() * dt
    if cfg["packed"]:
        args += (seq,)
        ids = seq.view(b, c, q)
        end = ids[..., -1:]
        weight *= ((end >= 0) & (ids == end))[:, None]

    # ssd_chunk_state_fwd_ref 原序 w * B * x，完整保留 Q 轴。每次只展开 8 个头的外积。
    out = torch.empty(b, c, h, n, p, device="cpu", dtype=torch.float32)
    for batch in range(b):
        for chunk in range(c):
            pos = slice(chunk * q, (chunk + 1) * q)
            right = mat[batch, pos].float().unsqueeze(-1)
            left = x[batch, pos].float().unsqueeze(-2)
            for first in range(0, h, 8):
                heads = slice(first, first + 8)
                w = weight[batch, heads, chunk].T[:, :, None, None]
                out[batch, chunk, heads] = (w * right * left[:, heads]).sum(0)
    return args, out.transpose(-1, -2)


def variants(case):
    return {
        "torch_decay_bmm": "框架计算 FP32 衰减权重，合并头和通道后做批量矩阵乘",
        "tl_decay_bmm": "TileLang 融合每块的衰减差、截断、指数与步长乘法，框架做掩码和批量矩阵乘",
    }


def _compile(rows, width):
    global tl, T
    import tilelang as tl
    import tilelang.language as T

    @tl.jit(out_idx=[-1])
    def decay(m, q):
        @T.prim_func
        def main(D: T.Tensor((m * q,), "float32"), A: T.Tensor((m * q,), "float32"),
                 C: T.Tensor((m * q,), "float32")):
            with T.Kernel(m // 2, is_npu=True) as (cid, vid):
                offset = (cid * 2 + vid) * q
                a = T.alloc_ub((q,), "float32")
                dt = T.alloc_ub((q,), "float32")
                zero = T.alloc_ub((q,), "float32")
                neg = T.alloc_ub((q,), "float32")
                diff = T.alloc_ub((q,), "float32")
                clipped = T.alloc_ub((q,), "float32")
                w = T.alloc_ub((q,), "float32")
                with T.Scope("V"):
                    T.copy(A[offset], a)
                    T.copy(D[offset], dt)
                    T.barrier_all()
                    # min(A[-1] - A, 0) = -max(A - A[-1], 0)
                    T.tile.sub(zero, a, a)
                    T.tile.mul(neg, a, -1.0)
                    T.barrier_all()
                    T.tile.add(diff, a, neg[q - 1])
                    T.barrier_all()
                    T.tile.max(clipped, diff, zero)
                    T.barrier_all()
                    T.tile.mul(diff, clipped, -1.0)
                    T.barrier_all()
                    T.tile.exp(w, diff)
                    T.barrier_all()
                    T.tile.mul(clipped, w, dt)
                    T.barrier_all()
                    T.copy(clipped, C[offset])

        return main

    return decay(rows, width)


def build(case, variant):
    import torch

    if variant not in variants(case):
        raise ValueError(variant)
    cfg = CASES[case]
    b, s, h, p = cfg["shape"]
    q, n = cfg["chunk_len"], cfg["state_size"]
    c = s // q
    kernel = _compile(b * h * c, q) if variant == "tl_decay_bmm" else None

    def run(x, mat, dt, da, seq=None):
        if kernel is None:
            weight = (da[..., -1:] - da).clamp_max(0.0).exp() * dt
        else:
            weight = kernel(dt.view(-1), da.view(-1)).view_as(dt)
        if seq is not None:
            ids = seq.view(b, c, q)
            end = ids[..., -1:]
            weight = weight * ((ids == end) & (end >= 0))[:, None]
        # 六例共享同一组 B。合并 H 和 P，不复制出 H 份 B。
        scaled = x.view(b, c, q, h, p).float() * weight.permute(0, 2, 3, 1).unsqueeze(-1)
        result = torch.bmm(scaled.view(b * c, q, h * p).transpose(1, 2), mat.view(b * c, q, n).float())
        return result.view(b, c, h, p, n)

    return run


def check(out, expected):
    import torch

    # FP32 输出，按块对照以限制最长序列的 CPU 临时分配。
    for actual, ref in zip(out.unbind(1), expected.unbind(1), strict=True):
        torch.testing.assert_close(actual, ref, rtol=1e-5, atol=1e-5)
