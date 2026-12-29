"""OpenTileIR/Triton implementation of MoEPostPermuteFwdOp."""
import torch
import triton
import triton.language as tl


@triton.jit
def _post_permute_kernel(
    rows_ptr, weights_ptr, inv_ptr, out_ptr,
    T, H: tl.constexpr, K: tl.constexpr,
    BLOCK_H: tl.constexpr, SCALE: tl.constexpr, EVEN_H: tl.constexpr,
):
    pid = tl.program_id(0)
    n_h = tl.cdiv(H, BLOCK_H)
    t = pid // n_h
    hib = pid % n_h
    h = hib * BLOCK_H + tl.arange(0, BLOCK_H)
    acc = tl.zeros((BLOCK_H,), tl.float32)
    if EVEN_H:
        for kk in tl.static_range(K):
            idx = tl.load(inv_ptr + t * K + kk).to(tl.int64)
            w = tl.load(weights_ptr + t * K + kk).to(tl.float32)
            x = tl.load(rows_ptr + idx * H + h)
            acc += x.to(tl.float32) * w
        if SCALE != 1.0:
            acc = acc * SCALE
        tl.store(out_ptr + t.to(tl.int64) * H + h, acc)
    else:
        mask = h < H
        for kk in tl.static_range(K):
            idx = tl.load(inv_ptr + t * K + kk).to(tl.int64)
            w = tl.load(weights_ptr + t * K + kk).to(tl.float32)
            x = tl.load(rows_ptr + idx * H + h, mask=mask, other=0.0)
            acc += x.to(tl.float32) * w
        if SCALE != 1.0:
            acc = acc * SCALE
        tl.store(out_ptr + t.to(tl.int64) * H + h, acc, mask=mask)


def _block_h(H: int) -> int:
    if H <= 128:
        return max(16, triton.next_power_of_2(H))
    return 1024


def moe_post_permute(expert_output, topk_weights, inverse_indices, out_dtype=None, epilogue=None, out=None):
    expert_output = expert_output.contiguous()
    topk_weights = topk_weights.contiguous()
    inverse_indices = inverse_indices.contiguous()
    T, K = topk_weights.shape
    H = expert_output.shape[-1]
    rows = expert_output.reshape(-1, H)
    if out is None:
        out = torch.empty((T, H), dtype=expert_output.dtype if out_dtype is None else out_dtype,
                          device=expert_output.device)
    scale = 1.0 if epilogue is None else float(getattr(epilogue, "routed_scaling_factor", 1.0))
    bh = _block_h(H)
    grid = (T * triton.cdiv(H, bh),)
    _post_permute_kernel[grid](
        rows, topk_weights, inverse_indices, out,
        T, H, K, bh, scale, H % bh == 0,
        num_warps=4,
    )
    return out
