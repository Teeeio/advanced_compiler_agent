"""OpenTileIR-route GQADenseWithLSEFwdOp wrapper.

Uses the public inference flash-attention operator with its built-in LSE
output (natural log) for the official causal GQA/MHA shapes, and a pure
PyTorch fallback for other parameter combinations.
"""
import math
import torch

_MASK_CACHE = {}


def _causal_mask(dev):
    key = (2048, dev.index)
    mask = _MASK_CACHE.get(key)
    if mask is None:
        mask = torch.triu(torch.ones((2048, 2048), dtype=torch.bool, device=dev), diagonal=1)
        _MASK_CACHE[key] = mask
    return mask


def _fallback(q, k, v, is_causal, window_left, window_right, scale, softcap=None):
    B, Sq, H, D = q.shape
    Skv = k.shape[1]
    Hkv = k.shape[2]
    group = H // Hkv
    qf = q.float().transpose(1, 2)
    kf = k.float().transpose(1, 2).repeat_interleave(group, dim=1)
    vf = v.float().transpose(1, 2).repeat_interleave(group, dim=1)
    logits = (qf @ kf.transpose(-1, -2)) * scale
    if softcap is not None and float(softcap) > 0:
        sc = float(softcap)
        logits = sc * torch.tanh(logits / sc)
    if is_causal:
        qi = torch.arange(Sq, device=q.device).view(Sq, 1)
        ki = torch.arange(Skv, device=q.device).view(1, Skv)
        keep = ki <= qi + (Skv - Sq)
        logits = logits.masked_fill(~keep, float("-inf"))
    if window_left is not None and window_left >= 0:
        qi = torch.arange(Sq, device=q.device).view(Sq, 1)
        ki = torch.arange(Skv, device=q.device).view(1, Skv)
        logits = logits.masked_fill(ki < qi - window_left, float("-inf"))
    lse = torch.logsumexp(logits, dim=-1)
    probs = torch.softmax(logits, dim=-1)
    out = (probs @ vf).transpose(1, 2).to(q.dtype).contiguous()
    return out, lse.contiguous()


def gqa_dense_with_lse_fwd(q, k, v, is_causal=False, window_size_left=-1,
                           window_size_right=-1, sm_scale=None, softcap=None):
    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()
    B, Sq, H, D = q.shape
    Skv = k.shape[1]
    Hkv = k.shape[2]
    scale = (D ** -0.5) if sm_scale is None else float(sm_scale)
    causal_ok = (is_causal and Sq == Skv and Sq <= 2048 and D == 128
                 and q.dtype in (torch.float16, torch.bfloat16)
                 and (window_size_left is None or window_size_left < 0)
                 and (window_size_right is None or window_size_right < 0)
                 and not softcap)
    if causal_ok:
        import torch_npu
        mask = _causal_mask(q.device)
        res = torch_npu.npu_fused_infer_attention_score(
            q, k, v, num_heads=H, num_key_value_heads=Hkv,
            input_layout="BSND", atten_mask=mask, scale=scale,
            sparse_mode=2, softmax_lse_flag=True,
        )
        lse = res[1].squeeze(-1)
        return res[0], lse
    return _fallback(q, k, v, is_causal, window_size_left, window_size_right, scale, softcap)
