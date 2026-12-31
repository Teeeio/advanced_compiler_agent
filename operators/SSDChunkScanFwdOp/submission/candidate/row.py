"""Direct Q256 SSD scan. Q256/P64/G1/N128 only, launch one program per batch/chunk/head."""
import triton
import triton.language as tl


@triton.jit
def _scan_row(X, CB, DA, DT, Cmat, PREV, Y,
                 H: tl.constexpr, G: tl.constexpr, NC: tl.constexpr,
                 Q: tl.constexpr, P: tl.constexpr, N: tl.constexpr):
    plane = tl.program_id(0)
    bc = plane // H
    head = plane % H
    base = ((bc // NC * H + head)*NC + bc % NC)*256
    i = tl.arange(0, 128)
    j = tl.arange(0, 64)
    tok0 = ((bc * 256 + i[:, None]) * H + head)*64 + j[None, :]
    tok1 = tok0 + 128*H*64
    a0 = tl.load(DA + base + i)
    dt0 = tl.load(DT + base + i).to(tl.float32)
    x0 = tl.load(X + tok0)
    # Input is [P,N] packed. Keep the N dimension contiguous until after the cast.
    prev_pn = tl.load(PREV + (plane*64+j[:, None])*128+i[None, :]).to(X.dtype.element_ty)
    prev = tl.trans(prev_pn)
    cindex = (bc*256+i[:, None])*128+i[None, :]
    c0 = tl.load(Cmat + cindex).to(tl.float32)
    ca0 = (c0 * tl.exp(a0[:, None])).to(X.dtype.element_ty)
    acc0 = tl.dot(ca0, prev)
    cbindex = (bc*256+i[:, None])*256+i[None, :]
    m = i[None, :] <= i[:, None]
    cb00 = tl.load(CB + cbindex).to(tl.float32)
    w00 = cb00*tl.exp(tl.minimum(a0[:, None]-a0[None, :], 0.))*dt0[None, :]
    w00p = tl.where(m,w00,0.).to(X.dtype.element_ty)
    y0 = tl.dot(w00p, x0, acc=acc0)
    tl.store(Y + tok0, y0)
    a1 = tl.load(DA + base + i + 128)
    c1 = tl.load(Cmat + cindex + 128*128).to(tl.float32)
    ca1 = (c1 * tl.exp(a1[:, None])).to(X.dtype.element_ty)
    acc1 = tl.dot(ca1, prev)
    cb10 = tl.load(CB + cbindex + 128*256).to(tl.float32)
    w10 = cb10*tl.exp(tl.minimum(a1[:, None]-a0[None, :], 0.))*dt0[None, :]
    acc1 = tl.dot(w10.to(X.dtype.element_ty), x0, acc=acc1)
    x1 = tl.load(X + tok1)
    dt1 = tl.load(DT + base + i + 128).to(tl.float32)
    cb11 = tl.load(CB + cbindex + 128*256 + 128).to(tl.float32)
    w11 = cb11*tl.exp(tl.minimum(a1[:, None]-a1[None, :], 0.))*dt1[None, :]
    w11p = tl.where(m,w11,0.).to(X.dtype.element_ty)
    y1 = tl.dot(w11p, x1, acc=acc1)
    tl.store(Y + tok1, y1)
