"""Use the exact R6 short OpenTileIR graphs. No scoring on traffic probes."""
from pathlib import Path
from hashlib import sha256
import re,sys
here=Path(__file__).resolve().parent
if not (here/"lower6.py").exists():
    sys.path.insert(0,str(here.parent/"r6"))
from lower6 import lower as r6,LONG,PLANES

def lower(ir,graph,mode):
    sig=sha256(graph).hexdigest()
    if mode.startswith("bus_"):
        import traffic
        _,kb,policy,grid=mode.split("_")
        assert sig==LONG
        out,stats=r6(ir,graph,"cut_flat")
        out=traffic.transform(out,int(kb)*1024,policy,int(grid))
        return out,dict(fused=0,vf4=0,dma=out.count("call void @llvm.hivm.MOV.OUT.TO.UB"))
    mode=mode.removeprefix("diag_")
    if mode in ("divide","taillane"):
        return r6(ir,graph,mode)
    assert mode in ("keep","overlap7","fold","combo","wide")
    out,stats=r6(ir,graph,"divide")
    if sig in (LONG,PLANES) and mode=="keep":
        # Remove only the 4<<60 NOTALLOC_KEEP hint from R5's input transfers.
        if sig==LONG:
            def clear(m):
                val=int(m[1])
                assert val>>60==4
                return "i64 "+str(val^(4<<60))
            out=re.sub(r"i64 (4\d{18})(?=, i64 )",clear,out)
        else:
            out=out.replace("or i64 %readcfg, 4611686018427387904","or i64 %readcfg, 0")
    if sig==PLANES and mode in ("overlap7","combo"):
        import overlap
        out=overlap.transform(out)
    if sig==LONG and mode in ("fold","combo","wide"):
        import fold
        out=fold.transform(out,mode=="wide")
    return out,stats
