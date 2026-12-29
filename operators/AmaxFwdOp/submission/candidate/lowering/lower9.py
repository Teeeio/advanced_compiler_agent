"""Amax R9. Baseline uses the R8 hidden-state pipeline and contiguous output."""
from hashlib import sha256
from pathlib import Path
import sys
here=Path(__file__).resolve().parent
if not (here/"lower8.py").exists():
    sys.path.insert(0,str(here.parent/"r8"))
from lower8 import lower as pipeline, LONG, PLANES, source8
import read9,write9

READ={"fast9","lane9","sweep9"}
WRITE={"line9","wave9","lead9"}

def lower(ir,graph,mode):
    sig=sha256(graph).hexdigest()
    out,stats=pipeline(ir,graph,"pipe8")
    if mode in ("diag_contiguous","diag_padded"):
        assert sig in (LONG,PLANES)
        return (padded(out,sig==LONG) if mode=="diag_padded" else out),stats
    diag=mode.startswith("diag_")
    mode=mode.removeprefix("diag_")
    path=mode
    assert path in READ | WRITE | {"pipe8"}
    if sig not in (LONG,PLANES):
        assert not diag
        return out,stats
    bf=sig==LONG
    if path in READ:
        out=read9.transform(out,bf,path)
        if path!="fast9":
            stats["dma"]=4
    if path in WRITE:
        out=write9.transform(out,bf,path)
    if not diag:
        return out,stats
    if path in READ or path=="pipe8":
        # Same input reads and barrier, no vector or store. Diagnostic only.
        omit=("call ptc_simdvf","call void @llvm.hivm.MOV.UB.TO.OUT.",".FLAG.IMM(i64 1, i64 5,")
        return "".join(line for line in out.splitlines(keepends=True) if not any(q in line for q in omit)),stats
    raise ValueError(mode)

def padded(ir,bf):
    # Diagnostic with separate 64-byte locations in BOTH UB and GM. Must
    # use the diagnostic launcher's oversized output buffer, never out=.
    lo=2 if bf else 4
    if bf:
        ir=ir.replace("%dest1 = inttoptr i64 196610","%dest1 = inttoptr i64 196672")
        ir=ir.replace("%out2 = inttoptr i64 196612","%out2 = inttoptr i64 196736")
    else:
        ir=ir.replace("%write = mul i64 %r, 2\n","%write = mul i64 %r, 64\n")
    i=ir.index("  %outcfg =")
    j=ir.index("  %start0 =",i)
    base=(1<<58)|(2<<25)
    desc=f"  %outcfg = select i1 %wide, i64 {base|((lo+1)<<4)}, i64 {base|(lo<<4)}\n"
    desc+=f"  %outstride = add i64 0, {(64<<40)|64}\n"
    ir=ir[:i]+desc+ir[j:]
    return ir.replace("%write = shl i64 %start, 1\n","%write = shl i64 %start, 6\n")
