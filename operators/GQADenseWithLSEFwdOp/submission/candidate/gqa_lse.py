"""GQADenseWithLSEFwdOp entry point.

Aligned causal square fp16/bf16 D=128 shapes (S a multiple of 128, S <= 2048)
use the custom persistent single-pass FlashAttention-2 + LSE mixed kernel.
All other shapes/parameters keep the PR #191 FIA + pure-PyTorch fallback.
"""
import torch

from gqa_lse_fwd import gqa_dense_with_lse_fwd as _fallback_fwd


def _fast_eligible(q, k, v, is_causal, window_left, window_right, sm_scale,
                   softcap):
    if not is_causal or softcap:
        return False
    if window_left is not None and window_left >= 0:
        return False
    if window_right is not None and window_right >= 0:
        return False
    if sm_scale is not None:
        return False
    B, Sq, H, D = q.shape
    if D != 128 or Sq % 128 != 0 or Sq == 0 or Sq > 2048:
        return False
    if q.dtype not in (torch.float16, torch.bfloat16):
        return False
    if k.shape[1] != Sq or v.shape[1] != Sq:
        return False
    if k.shape[2] != v.shape[2] or k.shape[3] != 128 or v.shape[3] != 128:
        return False
    Hkv = k.shape[2]
    if Hkv <= 0 or H % Hkv != 0:
        return False
    if B > 7 or H > 127:
        return False
    return True


def gqa_dense_with_lse_fwd(q, k, v, is_causal=False, window_size_left=-1,
                           window_size_right=-1, sm_scale=None, softcap=None):
    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()
    if _fast_eligible(q, k, v, is_causal, window_size_left, window_size_right,
                      sm_scale, softcap):
        from gqa_lse_flash_kernel import run_fast
        return run_fast(q, k, v)
    return _fallback_fwd(q, k, v, is_causal=is_causal,
                         window_size_left=window_size_left,
                         window_size_right=window_size_right,
                         sm_scale=sm_scale, softcap=softcap)
