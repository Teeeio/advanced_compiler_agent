"""GQADenseBwdOp on Ascend OpenTile."""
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
def _delta(DO, O, Delta, D: tl.constexpr, BD: tl.constexpr):
    r = tl.program_id(0)
    c = tl.arange(0,BD)
    a = tl.load(DO+r*D+c,c<D,0.).to(tl.float32)
    b = tl.load(O+r*D+c,c<D,0.).to(tl.float32)
    tl.store(Delta+r,tl.sum(a*b,0))


@triton.jit
def _grad_scores(S, DP, Delta, LSE, P, DS, scale, N: tl.constexpr,
                 LEFT: tl.constexpr, RIGHT: tl.constexpr, CAP: tl.constexpr,
                 BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    r = pid//tl.cdiv(N,BLOCK)
    i = r % N
    j = pid%tl.cdiv(N,BLOCK)*BLOCK + tl.arange(0,BLOCK)
    idx = r*N+j
    z = tl.load(LSE+r)
    delta = tl.load(Delta+r)
    score = tl.load(S+idx,j<N,0.) * scale
    dp = tl.load(DP+idx,j<N,0.)
    valid = j<N
    if LEFT >= 0:
        valid = valid & (j >= i-LEFT)
    if RIGHT >= 0:
        valid = valid & (j <= i+RIGHT)
    if CAP > 0:
        t = 2.0*tl.sigmoid(2.0*score/CAP)-1.0
        score = CAP*t
        dp_scale = scale*(1.-t*t)
    else:
        dp_scale = scale
    masked = tl.where(valid,score-z,-float("inf"))
    prob = tl.exp(tl.where(z == -float("inf"),-float("inf"),masked))
    ds = prob*(dp-delta)*dp_scale
    tl.store(P+idx,prob,j<N)
    tl.store(DS+idx,ds,j<N)


def gqa(do,q,k,v,o,lse,is_causal=True,window_size_left=-1,window_size_right=-1,
        sm_scale=None,softcap=None):
    b,n,h,d = q.shape
    g = k.shape[2]
    group = h//g
    def heads(x):
        return x.transpose(1,2).reshape(-1,n,d).contiguous()
    q,k,v,do,o = map(heads,(q,k,v,do,o))
    delta = torch.empty((b*h,n),device=q.device,dtype=torch.float32)
    _delta[(b*h*n,)](do,o,delta,d,triton.next_power_of_2(d))
    s = attention_bmm(q,k)
    dp = attention_bmm(do,v)
    prob = torch.empty_like(s,dtype=q.dtype)
    ds = torch.empty_like(prob)
    _grad_scores[(b*h*n*triton.cdiv(n,256),)](
        s,dp,delta,lse.contiguous(),prob,ds,float(sm_scale or d**-0.5),n,
        window_size_left,0 if is_causal else window_size_right,softcap or 0.,256)
    del s,dp
    dq = attention_bmm(ds,k.transpose(1,2),q.dtype)
    # Contract query-head and sequence dimensions in the same reduction.
    def reduce_heads(a, x):
        a = a.reshape(b*g,group,n,n).permute(0,3,1,2).reshape(b*g,n,group*n)
        x = x.reshape(b*g,group*n,d).transpose(1,2)
        return attention_bmm(a,x,q.dtype)
    dk = reduce_heads(ds,q)
    dv = reduce_heads(prob,do)
    return tuple(t.view(b,-1,n,d).transpose(1,2).contiguous() for t in (dq,dk,dv))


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


class GQADenseBwdOp(_OpenTileOp):
    def __init__(self, is_causal=False, window_size_left=-1, window_size_right=-1,
                 sm_scale=None, softcap=None, *, target=None):
        super().__init__(target=target)
        self.config = (is_causal, window_size_left, window_size_right, sm_scale, softcap)

    def forward(self, do, q, k, v, o, lse):
        return gqa(do, q, k, v, o, lse, *self.config)
