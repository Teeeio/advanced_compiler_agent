"""MLADecodeWithKVCacheFwdOp on Ascend OpenTile."""
import torch
import triton
import triton.language as tl


@triton.jit
def _bmm(A, B, C, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
         GROUP: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # A[batch,M,K] @ B[batch//group,N,K].T
    pid = tl.program_id(0)
    batch = pid // (tl.cdiv(M, BM) * tl.cdiv(N, BN))
    mi = pid // tl.cdiv(N, BN) % tl.cdiv(M, BM)
    ni = pid % tl.cdiv(N, BN)
    m = mi * BM + tl.arange(0, BM)
    n = ni * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), tl.float32)
    for j in range(tl.cdiv(K, BK)):
        k = j * BK + tl.arange(0, BK)
        a = tl.load(A + (batch*M+m[:, None])*K+k[None, :],
                    (m[:, None] < M) & (k[None, :] < K), 0)
        b = tl.load(B + (batch//GROUP*N+n[:, None])*K+k[None, :],
                    (n[:, None] < N) & (k[None, :] < K), 0)
        acc += tl.dot(a, tl.trans(b))
    tl.store(C + (batch*M+m[:, None])*N+n[None, :], acc,
             (m[:, None] < M) & (n[None, :] < N))


def bmm(a, b, dtype=torch.float32, *, tile=(32, 32, 32)):
    batch, m, k = a.shape
    g, n, kb = b.shape
    assert batch % g == 0 and k == kb and a.dtype == b.dtype
    out = torch.empty((batch, m, n), dtype=dtype, device=a.device)
    bm, bn, bk = tile
    _bmm[(batch * triton.cdiv(m, bm) * triton.cdiv(n, bn),)](
        a.contiguous(), b.contiguous(), out, m, n, k, batch//g, bm, bn, bk)
    return out


def attention_bmm(a, b, dtype=torch.float32):
    """Use larger tiles for aligned attention products with enough output blocks."""
    batch, m, k = a.shape
    n = b.shape[1]
    if m % 64 or n % 64 or k % 64:
        return bmm(a, b, dtype)
    # Retain parallelism for a single-request MLA value projection.
    bm = 32 if batch * (m // 64) * (n // 64) < 28 else 64
    return bmm(a, b, dtype, tile=(bm, 64, 64))


@triton.jit
def _normalize(X, Prob, LSE, scale, N: tl.constexpr, Q: tl.constexpr,
               BS: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    length = N
    if BS > 0:
        length = (row % Q + 1) // BS
    i = tl.arange(0, BLOCK)
    # Reduce a row in bounded-size pieces even for very long KV caches.
    partial = tl.full((BLOCK,), -float("inf"), tl.float32)
    for j in range(tl.cdiv(N, BLOCK)):
        idx = j*BLOCK+i
        x = tl.load(X+row*N+idx, idx<N, -float("inf"))
        partial = tl.maximum(partial, tl.where(idx<length, x*scale, -float("inf")))
    peak = tl.where(length > 0, tl.max(partial,0), 0.)
    total = tl.full((BLOCK,), 0., tl.float32)
    for j in range(tl.cdiv(N, BLOCK)):
        idx = j*BLOCK+i
        x = tl.load(X+row*N+idx, idx<N, -float("inf"))
        total += tl.where(idx<length, tl.exp(x*scale-peak), 0.)
    denom = tl.where(length > 0, tl.sum(total,0), 1.)
    if BS > 0:
        tl.store(LSE+row, peak+tl.log(denom))
    for j in range(tl.cdiv(N, BLOCK)):
        idx = j*BLOCK+i
        x = tl.load(X+row*N+idx, idx<N, -float("inf"))
        p = tl.where(idx<length, tl.exp(x*scale-peak)/denom, 0.)
        tl.store(Prob+row*N+idx, p, idx<N)


def normalize(x, dtype, scale, bs=0):
    b,q,n = x.shape
    prob = torch.empty_like(x,dtype=dtype)
    lse = torch.empty((b,q),device=x.device,dtype=dtype) if bs else None
    _normalize[(b*q,)](x,prob,lse,float(scale),n,q,bs,min(1024,max(32,triton.next_power_of_2(n))))
    return prob,lse


def mla(q, q_pe, k, k_pe):
    b,h,d = q.shape
    _,n,g,_ = k.shape
    if n == 0:
        return torch.zeros_like(q)
    pe = q_pe.shape[-1]
    # Group consecutive query heads by their KV head. Chunk batches to bound workspace.
    result = torch.empty_like(q, memory_format=torch.contiguous_format)
    step = max(1, (32*1024*1024)//(n*h))
    for lo in range(0,b,step):
        s = slice(lo,lo+step)
        bg = min(step,b-lo)*g
        query = torch.cat((q[s],q_pe[s]),-1).reshape(bg,h//g,d+pe)
        key = torch.cat((k[s],k_pe[s]),-1).transpose(1,2).reshape(bg,n,d+pe)
        logits = attention_bmm(query,key)
        prob,_ = normalize(logits,q.dtype,(d+pe)**-0.5)
        val = k[s].permute(0,2,3,1).reshape(bg,d,n)
        result[s].copy_(attention_bmm(prob,val,q.dtype).reshape(-1,h,d))
    return result


class _OpenTileOp:
    def __init__(self, *, target=None):
        if target not in (None, "opentile", "opentile_ascend"):
            raise ValueError("Only the OpenTile Ascend target is supported")

    def __call__(self, *args, **kwargs):
        if triton.runtime.driver.active.get_current_target().backend != "opentile_ascend":
            raise RuntimeError("Expected TRITON_BACKEND=opentile on Ascend")
        devices = {t.device for t in (*args, *kwargs.values()) if isinstance(t, torch.Tensor)}
        if devices != {torch.device("npu", torch.npu.current_device())}:
            raise ValueError("Inputs and output must be on the current NPU")
        return self.forward(*args, **kwargs)


class MLADecodeWithKVCacheFwdOp(_OpenTileOp):
    forward = staticmethod(mla)
