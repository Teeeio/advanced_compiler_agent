"""OpenTileIR/Triton GLAChunkBwdOp (D=64, chunk_size=64).

Two kernels: a per-head sequential forward-state/backward-dh carry, and one
chunk-parallel kernel producing all four gradients. Gate exponentials are
reused via reciprocals, suffix accumulation uses a forward scan, the chunk
state workspace and non-gate dots use the input dtype (fp16/bf16), and the
final dv contractions are fused into the gradient kernel.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _gla_state_dh_kernel(q_ptr, k_ptr, v_ptr, g_ptr, do_ptr, h0_ptr, dht_ptr,
                         hws_ptr, dhws_ptr, S, H, NC, NBH,
                         C: tl.constexpr, K: tl.constexpr, V: tl.constexpr,
                         SCALE: tl.constexpr, BF16: tl.constexpr):
    pid = tl.program_id(0)
    kk = tl.arange(0, K)
    vv = tl.arange(0, V)
    tt = tl.arange(0, C)
    if BF16:
        dt: tl.constexpr = tl.bfloat16
    else:
        dt: tl.constexpr = tl.float16
    if pid < NBH:
        bh = pid
        b = bh // H
        h = bh % H
        h_off0 = (((b * (NC + 1)) * H + h) * K * V) + kk[:, None] * V + vv[None, :]
        h_state = tl.load(h0_ptr + h_off0).to(tl.float32)
        for c in tl.range(0, NC):
            ws_off = (((b * NC + c) * H + h) * K * V) + kk[:, None] * V + vv[None, :]
            tl.store(hws_ptr + ws_off, h_state.to(hws_ptr.dtype.element_ty))
            s = c * C + tt
            tok_base = b * S * H + h
            kv_off = s[:, None] * (H * K) + tok_base * K + kk[None, :]
            k_t = tl.load(k_ptr + kv_off).to(tl.float32)
            g_t = tl.load(g_ptr + kv_off).to(tl.float32)
            v_off = s[:, None] * (H * V) + tok_base * V + vv[None, :]
            v_t = tl.load(v_ptr + v_off).to(tl.float32)
            gc = tl.cumsum(g_t, axis=0)
            gl = tl.sum(g_t, axis=0)
            kadj = k_t * tl.exp(gl[None, :] - gc)
            h_state = h_state * tl.exp(gl)[:, None] + tl.dot(tl.trans(kadj).to(dt), v_t.to(dt))
    else:
        bh = pid - NBH
        b = bh // H
        h = bh % H
        dh_off = ((b * H + h) * K * V) + kk[:, None] * V + vv[None, :]
        dh = tl.load(dht_ptr + dh_off).to(tl.float32)
        for idx in tl.range(0, NC):
            c = NC - 1 - idx
            dh_ws_off = (((b * H + h) * NC + c) * K * V) + kk[:, None] * V + vv[None, :]
            tl.store(dhws_ptr + dh_ws_off, dh.to(dhws_ptr.dtype.element_ty))
            s = c * C + tt
            tok_base = b * S * H + h
            qk_off = s[:, None] * (H * K) + tok_base * K + kk[None, :]
            g_t = tl.load(g_ptr + qk_off).to(tl.float32)
            q_t = tl.load(q_ptr + qk_off).to(tl.float32)
            vv_off = s[:, None] * (H * V) + tok_base * V + vv[None, :]
            do_t = tl.load(do_ptr + vv_off).to(tl.float32)
            gc = tl.cumsum(g_t, axis=0)
            gl = tl.sum(g_t, axis=0)
            qg = (q_t * SCALE) * tl.exp(gc)
            dh = dh * tl.exp(gl)[:, None] + tl.dot(tl.trans(qg).to(dt), do_t.to(dt))

@triton.jit
def _gla_grads_kernel(q_ptr, k_ptr, v_ptr, g_ptr, hws_ptr, dhws_ptr, do_ptr,
                       dq_ptr, dk_ptr, dg_ptr, dv_ptr,
                       S, H, NC, C: tl.constexpr, K: tl.constexpr, V: tl.constexpr,
                       SCALE: tl.constexpr, BF16: tl.constexpr):
    pid = tl.program_id(0)
    bh = pid // NC
    c = pid % NC
    b = bh // H
    h = bh % H
    kk = tl.arange(0, K)
    vv = tl.arange(0, V)
    tt = tl.arange(0, C)
    tri_b = tt[:, None] >= tt[None, :]
    ws_off = (((b * NC + c) * H + h) * K * V) + kk[:, None] * V + vv[None, :]
    h_in = tl.load(hws_ptr + ws_off).to(tl.float32)
    dh_ws_off = (((b * H + h) * NC + c) * K * V) + kk[:, None] * V + vv[None, :]
    dh = tl.load(dhws_ptr + dh_ws_off).to(tl.float32)
    s = c * C + tt
    tok_base = b * S * H + h
    qk_off = s[:, None] * (H * K) + tok_base * K + kk[None, :]
    q_t = tl.load(q_ptr + qk_off).to(tl.float32)
    k_t = tl.load(k_ptr + qk_off).to(tl.float32)
    g_t = tl.load(g_ptr + qk_off).to(tl.float32)
    vv_off = s[:, None] * (H * V) + tok_base * V + vv[None, :]
    v_t = tl.load(v_ptr + vv_off).to(tl.float32)
    do_t = tl.load(do_ptr + vv_off).to(tl.float32)
    gc = tl.cumsum(g_t, axis=0)
    gl = tl.sum(g_t, axis=0)
    El = tl.exp(gl)
    E = tl.exp(gc)
    Em = 1.0 / E
    Eadj = El[None, :] * Em
    Qs = q_t * SCALE
    qg = Qs * E
    ku = k_t * Em
    kadj = k_t * Eadj
    if BF16:
        dt: tl.constexpr = tl.bfloat16
    else:
        dt: tl.constexpr = tl.float16
    dA = tl.dot(do_t.to(dt), tl.trans(v_t.to(dt)))
    dA = tl.where(tri_b, dA, 0.0)
    dEl = tl.sum(dh * h_in, axis=1)
    dkadj = tl.dot(v_t.to(dt), tl.trans(dh.to(dt)))
    dqg_i = tl.dot(do_t.to(dt), tl.trans(h_in.to(dt)))
    dqg = dqg_i + tl.dot(dA.to(tl.bfloat16), ku.to(tl.bfloat16))
    dku = tl.dot(tl.trans(dA.to(tl.bfloat16)), qg.to(tl.bfloat16))
    dK = dku * Em + dkadj * Eadj
    dQ = (dqg * E) * SCALE
    dgc = dqg * qg - dku * ku - dkadj * kadj
    dgl = dEl * El + tl.sum(dkadj * kadj, axis=0)
    # Reverse inclusive scan without a reverse scan primitive.
    dgc_sum = tl.sum(dgc, axis=0)
    dgc_cs = tl.cumsum(dgc, axis=0)
    dg_t = (dgc_sum[None, :] - dgc_cs + dgc) + dgl[None, :]
    A = tl.dot(qg.to(tl.bfloat16), tl.trans(ku.to(tl.bfloat16)))
    A = tl.where(tri_b, A, 0.0)
    dV = tl.dot(tl.trans(A.to(dt)), do_t.to(dt)) + tl.dot(kadj.to(dt), dh.to(dt))
    tl.store(dq_ptr + qk_off, dQ)
    tl.store(dk_ptr + qk_off, dK)
    tl.store(dg_ptr + qk_off, dg_t)
    tl.store(dv_ptr + vv_off, dV)




def gla_chunk_bwd(q, k, v, g, h, do, dht, chunk_size=64, scale=-1.0, has_initial_state=False):
    q = q.contiguous(); k = k.contiguous(); v = v.contiguous()
    g = g.contiguous(); h = h.contiguous(); do = do.contiguous(); dht = dht.contiguous()
    B, S, H, DK = q.shape
    DV = v.shape[-1]
    C = int(chunk_size)
    NC = S // C
    sc = (DK ** -0.5) if scale <= 0 else float(scale)
    hws = torch.empty((B, NC, H, DK, DV), dtype=q.dtype, device=q.device)
    dhws = torch.empty((B, H, NC, DK, DV), dtype=q.dtype, device=q.device)
    dq = torch.empty((B, S, H, DK), dtype=torch.float32, device=q.device)
    dk = torch.empty((B, S, H, DK), dtype=torch.float32, device=q.device)
    dv = torch.empty((B, S, H, DV), dtype=torch.float32, device=q.device)
    dg = torch.empty((B, S, H, DK), dtype=torch.float32, device=q.device)
    isbf = q.dtype == torch.bfloat16
    _gla_state_dh_kernel[(2 * B * H,)](q, k, v, g, do, h, dht, hws, dhws, S, H, NC,
                                      B * H, C, DK, DV, sc, isbf, num_warps=4)
    _gla_grads_kernel[(B * H * NC,)](q, k, v, g, hws, dhws, do, dq, dk, dg, dv,
                                      S, H, NC, C, DK, DV, sc, isbf, num_warps=4)
    return dq, dk, dv, dg
