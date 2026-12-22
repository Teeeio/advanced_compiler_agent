"""910B2C TopP. Move only the ordered 16-lane accumulation into TileLang."""

if __package__:
    from . import topp_stable as stable
else:
    import topp_stable as stable

OP, inputs, check = stable.OP, stable.inputs, stable.check
CASES = {name: dict(cfg, backend="hybrid") for name, cfg in stable.CASES.items()}


def variants(case):
    return {
        "torch_lane_gather": stable.variants(case)["torch_lane_gather"],
        "tl_lane_gather": "TileLang 顺序累加 16 路 FP32，复用原始框架排序与 gather 阈值",
    }


def _compile(rows, width):
    global tl, T
    import tilelang as tl
    import tilelang.language as T

    @tl.jit(out_idx=[-1])
    def lane_sum(m, n):
        @T.prim_func
        def main(A: T.Tensor((m, n), "float32"), C: T.Tensor((m, 16), "float32")):
            # The two vector cores for a row own disjoint 32-byte halves.
            # Every study width is a multiple of 128, including the 1-row cases.
            with T.Kernel(m, is_npu=True) as (pid, vid):
                block = T.alloc_ub((1, 128), "float32")
                acc = T.alloc_ub((1, 8), "float32")
                with T.Scope("V"):
                    T.copy(A[pid, vid * 8], acc)
                    T.barrier_all()
                    for k in T.serial(n // 128):
                        T.copy(A[pid, k * 128], block)
                        T.barrier_all()
                        for j in T.serial(8):
                            if k * 8 + j > 0:
                                start = j * 16 + vid * 8
                                T.tile.add(acc, acc, block[0, start:start + 8])
                                T.pipe_barrier("V")
                        T.barrier_all()
                    T.copy(acc, C[pid, vid * 8])

        return main

    return lane_sum(rows, width)


def build(case, variant):
    import torch

    if variant == "torch_lane_gather":
        return stable.build(case, variant)
    if variant != "tl_lane_gather":
        raise ValueError(variant)
    if torch.backends.cpu.get_cpu_capability() != "AVX512":
        raise RuntimeError("16-lane TopP requires the AVX512 worker oracle")
    kernel = _compile(*CASES[case]["shape"])

    def run(logits, p):
        x = logits.float()
        weights = stable._weights(x - x.amax(-1, keepdim=True))
        denom = kernel(weights)
        # Same Linux horizontal fold and TopP pipeline as torch_lane_gather.
        while denom.size(1) > 1:
            left, right = denom.chunk(2, dim=1)
            denom = left + right
        inv = denom.reciprocal()
        probs = weights * (inv + inv * stable._compensated(1., -denom, inv))
        ordered = probs.sort(-1, descending=True).values
        whole = (ordered * 2**23).round() * 2**-23
        prefix = whole.cumsum(-1) + (ordered - whole).cumsum(-1) - ordered
        remove = prefix >= p[:, None]
        count = (~remove).sum(-1, keepdim=True, dtype=torch.int32)
        boundary = ordered.gather(1, (count - 1).clamp_min(0).long())
        boundary = boundary.masked_fill(count == 0, torch.inf)
        return logits.masked_fill(probs < boundary, -torch.inf)

    return run
