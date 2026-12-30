"""Experimental complete Mamba2 SSD chain for the eight frozen full-chunk cases."""
import os
import triton
import triton.language as tl
from weighted_input import preprocess_dt, weighted_input


@triton.jit
def _coupling(B, Cmat, CB, G: tl.constexpr, NC: tl.constexpr,
              Q: tl.constexpr, N: tl.constexpr, BN: tl.constexpr):
    group_plane = tl.program_id(0)
    group = group_plane % G
    chunk = (group_plane // G) % NC
    batch = group_plane // (G * NC)
    r = tl.program_id(1) * 32 + tl.arange(0, 32)
    s = tl.program_id(2) * 64 + tl.arange(0, 64)
    n = tl.arange(0, BN)
    co = ((batch*NC*Q+chunk*Q+r[:,None])*G+group)*N+n[None,:]
    bo = ((batch*NC*Q+chunk*Q+s[None,:])*G+group)*N+n[:,None]
    cv = tl.load(Cmat+co, (r[:,None]<Q)&(n[None,:]<N), other=0)
    bv = tl.load(B+bo, (s[None,:]<Q)&(n[:,None]<N), other=0)
    acc = tl.dot(cv,bv)
    acc = tl.where(s[None,:]<=r[:,None],acc,0.)
    tl.store(CB+(group_plane*Q+r[:,None])*Q+s[None,:],
             acc,(r[:,None]<Q)&(s[None,:]<Q))


@triton.jit
def _chunk_states(WX, B, STATE, H: tl.constexpr, G: tl.constexpr,
                  NC: tl.constexpr, Q: tl.constexpr,
                  P: tl.constexpr, N: tl.constexpr):
    plane=tl.program_id(0)
    head=plane%H
    chunk=(plane//H)%NC
    batch=plane//(H*NC)
    group=head//(H//G)
    p=tl.arange(0,64)
    n=tl.program_id(1)*64+tl.arange(0,64)
    k=tl.arange(0,32)
    acc=tl.full((64,64),0,tl.float32)
    for step in range(triton.cdiv(Q,32)):
        t=step*32+k
        wx=tl.load(WX+(plane*Q+t[None,:])*P+p[:,None],
                    (t[None,:]<Q)&(p[:,None]<P),other=0)
        bv=tl.load(B+((batch*NC*Q+chunk*Q+t[:,None])*G+group)*N+n[None,:],
                    (t[:,None]<Q)&(n[None,:]<N),other=0)
        acc+=tl.dot(wx,bv)
    tl.store(STATE+(plane*P+p[:,None])*N+n[None,:],
             acc,(p[:,None]<P)&(n[None,:]<N))


@triton.jit
def _state_passing(STATE,DA,INIT,PREV,FINAL,H:tl.constexpr,
                   NC:tl.constexpr,Q:tl.constexpr,W:tl.constexpr,
                   HAS_INIT:tl.constexpr,WB:tl.constexpr):
    bh=tl.program_id(0)
    batch=bh//H
    head=bh%H
    w=tl.program_id(1)*WB+tl.arange(0,WB)
    current=tl.full((WB,),0,tl.float32)
    if HAS_INIT:
        current=tl.load(INIT+bh*W+w,w<W,other=0)
    for chunk in range(NC):
        plane=(batch*NC+chunk)*H+head
        tl.store(PREV+plane*W+w,current,w<W)
        decay=tl.exp(tl.load(DA+((batch*H+head)*NC+chunk)*Q+Q-1))
        state=tl.load(STATE+plane*W+w,w<W,other=0)
        current=current*decay+state
    tl.store(FINAL+bh*W+w,current,w<W)


@triton.jit
def _scan(X,CB,DA,DT,Cmat,PREV,Y,H:tl.constexpr,G:tl.constexpr,
          NC:tl.constexpr,Q:tl.constexpr,P:tl.constexpr,N:tl.constexpr,BM:tl.constexpr,BK:tl.constexpr):
    plane=tl.program_id(0)
    head=plane%H
    chunk=(plane//H)%NC
    batch=plane//(H*NC)
    group=head//(H//G)
    row=tl.program_id(1)*BM+tl.arange(0,BM)
    p=tl.arange(0,64)
    k=tl.arange(0,BK)
    da_base=((batch*H+head)*NC+chunk)*Q
    ar=tl.load(DA+da_base+row,row<Q,other=0)
    acc=tl.full((BM,64),0,tl.float32)
    for step in range(((tl.program_id(1)+1)*BM+BK-1)//BK):
        col=step*BK+k
        ac=tl.load(DA+da_base+col,col<Q,other=0)
        dt=tl.load(DT+da_base+col,col<Q,other=0).to(tl.float32)
        cb=tl.load(CB+(((batch*NC+chunk)*G+group)*Q+row[:,None])*Q+col[None,:],
                    (row[:,None]<Q)&(col[None,:]<Q),other=0).to(tl.float32)
        w=cb*tl.exp(tl.minimum(ar[:,None]-ac[None,:],0.))*dt[None,:]
        w=tl.where(col[None,:]<=row[:,None],w,0.).to(X.dtype.element_ty)
        xv=tl.load(X+((batch*NC*Q+chunk*Q+col[:,None])*H+head)*P+p[None,:],
                    (col[:,None]<Q)&(p[None,:]<P),other=0)
        acc+=tl.dot(w,xv)
    history=tl.full((BM,64),0,tl.float32)
    for step in range(triton.cdiv(N,BK)):
        n=step*BK+k
        cv=tl.load(Cmat+((batch*NC*Q+chunk*Q+row[:,None])*G+group)*N+n[None,:],
                    (row[:,None]<Q)&(n[None,:]<N),other=0)
        pv=tl.load(PREV+(plane*P+p[None,:])*N+n[:,None],
                    (p[None,:]<P)&(n[:,None]<N),other=0)
        history+=tl.dot(cv,pv)
    result=acc+history*tl.exp(ar[:,None])
    tl.store(Y+((batch*NC*Q+chunk*Q+row[:,None])*H+head)*P+p[None,:],
             result,(row[:,None]<Q)&(p[None,:]<P))


class Mamba2FwdOp:
    def __init__(self,chunk_size=256,dt_softplus=True):
        self.chunk_size=chunk_size
        self.dt_softplus=dt_softplus

    def __call__(self,x,dt,A,B,C,dt_bias=None,initial_states=None):
        return self.forward(x,dt,A,B,C,dt_bias,initial_states)

    def forward(self,x,dt,A,B,C,dt_bias=None,initial_states=None):
        if x.ndim!=4 or B.ndim!=4 or B.shape!=C.shape:
            raise ValueError('Expected x[B,S,H,P] and B/C[B,S,G,N]')
        batch,seq,h,p=x.shape
        bb,bs,g,n=B.shape
        q=self.chunk_size
        if (bb,bs)!=(batch,seq) or q!=256 or p!=64 or n!=128 or g!=1 or seq%q:
            raise ValueError('Experimental scope: Q256,P64,N128,G1 and full chunks')
        inputs=[x,dt,A,B,C]+([] if dt_bias is None else [dt_bias])+([] if initial_states is None else [initial_states])
        if any(v.device!=x.device or not v.is_contiguous() for v in inputs):
            raise ValueError('Contiguous inputs on one device required')
        if B.dtype!=x.dtype or C.dtype!=x.dtype:
            raise ValueError('X/B/C storage types must match')
        if initial_states is not None and (tuple(initial_states.shape)!=(batch,h,p,n) or str(initial_states.dtype)!='torch.float32'):
            raise ValueError('Initial states must be FP32 [B,H,P,N]')
        nc=seq//q
        stored,da=preprocess_dt(dt,A,chunk_size=q,out_dtype=x.dtype,
                               dt_bias=dt_bias,dt_softplus=self.dt_softplus)
        wx=weighted_input(x,stored,da)
        cb=x.new_empty((batch,nc,g,q,q))
        state=dt.new_empty((batch,nc,h,p,n))
        prev=x.new_empty((batch,nc,h,p,n))
        final=dt.new_empty((batch,h,p,n))
        y=dt.new_empty((batch,seq,h,p))
        opts=dict(enable_fp_fusion=False)
        _coupling[(batch*nc*g,triton.cdiv(q,32),triton.cdiv(q,64))](
            B,C,cb,g,nc,q,n,triton.next_power_of_2(n),**opts)
        _chunk_states[(batch*nc*h,triton.cdiv(n,64))](wx,B,state,h,g,nc,q,p,n,**opts)
        tw=int(os.environ.get('MAMBA2_STATE_W','256'))
        if tw not in (256,1024,2048,4096,8192):raise ValueError('Invalid state width')
        _state_passing[(batch*h,triton.cdiv(p*n,tw))](state,da,
            state if initial_states is None else initial_states,prev,final,
            h,nc,q,p*n,initial_states is not None,tw,**opts)
        bm=int(os.environ.get('MAMBA2_SCAN_M','32'))
        bk=int(os.environ.get('MAMBA2_SCAN_K','32'))
        if bm not in (32,64,128,256) or bk not in (32,64,128):raise ValueError('Invalid scan tile')
        _scan[(batch*nc*h,triton.cdiv(q,bm))](x,cb,da,stored,C,prev,y,h,g,nc,q,p,n,bm,bk,**opts)
        return y,final
