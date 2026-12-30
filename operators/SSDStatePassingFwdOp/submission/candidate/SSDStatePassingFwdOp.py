"""OpenTileIR/Triton SSDStatePassingFwdOp inter-chunk state scan."""
import argparse
import torch
import triton
import triton.language as tl
import torch_npu  # noqa: F401 -- registers torch.npu


@triton.jit
def _ssd_state_passing_kernel(
    states_ptr,
    dA_ptr,
    init_ptr,
    prev_ptr,
    final_ptr,
    H,
    N,
    NC,
    BLOCK: tl.constexpr,
    HAS_INIT: tl.constexpr,
):
    bh = tl.program_id(0)
    nb = tl.program_id(1)
    bh64 = bh.to(tl.int64)
    b = bh64 // H
    h = bh64 % H
    offs = nb * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N

    if HAS_INIT:
        s = tl.load(init_ptr + bh64 * N + offs, mask=mask, other=0.0).to(tl.float32)
    else:
        s = tl.zeros([BLOCK], dtype=tl.float32)

    chunk_stride = H.to(tl.int64) * N
    state_base = (b * NC * H + h) * N + offs
    dA_base = (b * H + h) * NC

    for c in tl.range(0, NC):
        cur = state_base + c * chunk_stride
        scale = tl.exp(tl.load(dA_ptr + dA_base + c))
        u = tl.load(states_ptr + cur, mask=mask, other=0.0).to(tl.float32)
        new_s = scale * s + u
        tl.store(prev_ptr + cur, s, mask=mask)
        s = new_s

    tl.store(final_ptr + bh64 * N + offs, s, mask=mask)


@triton.jit
def _ssd_state_passing_kernel_u8(
    states_ptr,
    dA_ptr,
    init_ptr,
    prev_ptr,
    final_ptr,
    H,
    N,
    NC,
    BLOCK: tl.constexpr,
    HAS_INIT: tl.constexpr,
):
    bh = tl.program_id(0)
    nb = tl.program_id(1)
    bh64 = bh.to(tl.int64)
    b = bh64 // H
    h = bh64 % H
    offs = nb * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    if HAS_INIT:
        s = tl.load(init_ptr + bh64 * N + offs, mask=mask, other=0.0).to(tl.float32)
    else:
        s = tl.zeros([BLOCK], dtype=tl.float32)
    chunk_stride = H.to(tl.int64) * N
    state_base = (b * NC * H + h) * N + offs
    dA_base = (b * H + h) * NC

    for g in tl.range(0, NC // 8):
        c0 = g * 8
        sc0 = tl.exp(tl.load(dA_ptr + dA_base + c0 + 0))
        u0 = tl.load(states_ptr + state_base + (c0 + 0) * chunk_stride, mask=mask, other=0.0).to(tl.float32)
        sc1 = tl.exp(tl.load(dA_ptr + dA_base + c0 + 1))
        u1 = tl.load(states_ptr + state_base + (c0 + 1) * chunk_stride, mask=mask, other=0.0).to(tl.float32)
        sc2 = tl.exp(tl.load(dA_ptr + dA_base + c0 + 2))
        u2 = tl.load(states_ptr + state_base + (c0 + 2) * chunk_stride, mask=mask, other=0.0).to(tl.float32)
        sc3 = tl.exp(tl.load(dA_ptr + dA_base + c0 + 3))
        u3 = tl.load(states_ptr + state_base + (c0 + 3) * chunk_stride, mask=mask, other=0.0).to(tl.float32)
        sc4 = tl.exp(tl.load(dA_ptr + dA_base + c0 + 4))
        u4 = tl.load(states_ptr + state_base + (c0 + 4) * chunk_stride, mask=mask, other=0.0).to(tl.float32)
        sc5 = tl.exp(tl.load(dA_ptr + dA_base + c0 + 5))
        u5 = tl.load(states_ptr + state_base + (c0 + 5) * chunk_stride, mask=mask, other=0.0).to(tl.float32)
        sc6 = tl.exp(tl.load(dA_ptr + dA_base + c0 + 6))
        u6 = tl.load(states_ptr + state_base + (c0 + 6) * chunk_stride, mask=mask, other=0.0).to(tl.float32)
        sc7 = tl.exp(tl.load(dA_ptr + dA_base + c0 + 7))
        u7 = tl.load(states_ptr + state_base + (c0 + 7) * chunk_stride, mask=mask, other=0.0).to(tl.float32)
        p0 = s
        s0 = sc0 * s + u0
        p1 = s0
        s1 = sc1 * s0 + u1
        p2 = s1
        s2 = sc2 * s1 + u2
        p3 = s2
        s3 = sc3 * s2 + u3
        p4 = s3
        s4 = sc4 * s3 + u4
        p5 = s4
        s5 = sc5 * s4 + u5
        p6 = s5
        s6 = sc6 * s5 + u6
        p7 = s6
        s7 = sc7 * s6 + u7
        tl.store(prev_ptr + state_base + (c0 + 0) * chunk_stride, p0, mask=mask)
        tl.store(prev_ptr + state_base + (c0 + 1) * chunk_stride, p1, mask=mask)
        tl.store(prev_ptr + state_base + (c0 + 2) * chunk_stride, p2, mask=mask)
        tl.store(prev_ptr + state_base + (c0 + 3) * chunk_stride, p3, mask=mask)
        tl.store(prev_ptr + state_base + (c0 + 4) * chunk_stride, p4, mask=mask)
        tl.store(prev_ptr + state_base + (c0 + 5) * chunk_stride, p5, mask=mask)
        tl.store(prev_ptr + state_base + (c0 + 6) * chunk_stride, p6, mask=mask)
        tl.store(prev_ptr + state_base + (c0 + 7) * chunk_stride, p7, mask=mask)
        s = s7
    for c in tl.range((NC // 8) * 8, NC):
        cur = state_base + c * chunk_stride
        scale = tl.exp(tl.load(dA_ptr + dA_base + c))
        u = tl.load(states_ptr + cur, mask=mask, other=0.0).to(tl.float32)
        new_s = scale * s + u
        tl.store(prev_ptr + cur, s, mask=mask)
        s = new_s
    tl.store(final_ptr + bh64 * N + offs, s, mask=mask)


def ssd_state_passing(states, dA_chunk_cumsum, initial_states=None, block=None):
    states = states.contiguous()
    dA = dA_chunk_cumsum.contiguous()
    B, NC, H, N = states.shape
    if block is None:
        block = min(4096, max(128, 1 << (N.bit_length() - 1)))
    dev = states.device
    prev = torch.empty((B, NC, H, N), dtype=torch.float32, device=dev)
    final = torch.empty((B, H, N), dtype=torch.float32, device=dev)
    has_init = initial_states is not None
    if has_init:
        init = initial_states.contiguous().to(torch.float32)
    else:
        init = dA.reshape(-1)  # unused placeholder (HAS_INIT=False)
    grid = (B * H, triton.cdiv(N, block))
    if block <= 512 and NC % 8 == 0:
        _ssd_state_passing_kernel_u8[grid](
            states, dA, init, prev, final,
            H, N, NC,
            BLOCK=block, HAS_INIT=has_init, num_warps=4,
        )
    else:
        _ssd_state_passing_kernel[grid](
            states, dA, init, prev, final,
            H, N, NC,
            BLOCK=block, HAS_INIT=has_init, num_warps=4,
        )
    return prev, final


def golden_ssd_state_passing(states, dA_chunk_cumsum, initial_states=None):
    """Independent CPU PyTorch float32 reference."""
    st = torch.as_tensor(states.detach().cpu(), dtype=torch.float32)
    da = torch.as_tensor(dA_chunk_cumsum.detach().cpu(), dtype=torch.float32)
    B, C, H, N = st.shape
    if initial_states is None:
        s = torch.zeros((B, H, N), dtype=torch.float32)
    else:
        s = torch.as_tensor(initial_states.detach().cpu(), dtype=torch.float32)
    outs = []
    for c in range(C):
        outs.append(s.clone())
        scale = torch.exp(da[:, :, c]).unsqueeze(-1)
        s = scale * s + st[:, c]
    prev = torch.stack(outs, dim=1)
    return prev, s


def _check(B, NC, H, N, dtype=torch.bfloat16, has_init=True, seed=0):
    dev = torch.device("npu")
    torch.manual_seed(seed)
    states = (torch.randn(B, NC, H, N) * 0.1).to(dtype).to(dev)
    dA = (-torch.rand(B, H, NC) * 0.5).to(torch.float32).to(dev)
    init = (torch.randn(B, H, N) * 0.1).to(torch.float32).to(dev) if has_init else None
    got_prev, got_final = ssd_state_passing(states, dA, init)
    ref_prev, ref_final = golden_ssd_state_passing(states, dA, init)
    torch.testing.assert_close(got_prev.cpu(), ref_prev, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(got_final.cpu(), ref_final, atol=1e-5, rtol=1e-5)


def run_L0():
    _check(1, 4, 2, 128, torch.bfloat16, True, seed=1)
    _check(1, 4, 2, 128, torch.float16, False, seed=2)
    _check(1, 4, 2, 128, torch.float32, True, seed=3)


def run_L1():
    _check(1, 16, 64, 128, torch.bfloat16, False, seed=4)
    _check(2, 8, 4, 257, torch.float16, True, seed=5)


def run_L2():
    _check(2, 128, 80, 128, torch.float16, False, seed=6)
    _check(1, 16, 64, 8192, torch.float32, True, seed=7)


def run_boundary():
    _check(1, 1, 2, 1, torch.float32, True, seed=8)
    _check(1, 3, 2, 255, torch.bfloat16, False, seed=9)
    _check(1, 3, 2, 513, torch.float16, True, seed=10)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--level", choices=["L0", "L1", "L2", "boundary", "all"], default="L0")
    args = parser.parse_args()
    table = {"L0": run_L0, "L1": run_L1, "L2": run_L2, "boundary": run_boundary}
    if args.level == "all":
        for fn in table.values():
            fn()
    else:
        table[args.level]()
    print("[PRECISION_PASS]")
