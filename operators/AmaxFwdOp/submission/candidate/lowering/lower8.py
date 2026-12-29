"""Continuous-output specializations of the fixed Amax OpenTileIR graphs."""
from hashlib import sha256
from pathlib import Path
import sys
import json

here = Path(__file__).resolve().parent
if not (here/"lower7.py").is_file():
    sys.path.insert(0,str(here.parent/"r7"))
from lower7 import lower as previous
from short import LONG, PLANES, HBF, HFP, UB, GM
from candidate import place
import small8, medium8

def source8(src, identity, mode):
    src, identity = place(src, identity)
    if mode.split("_")[0] == "resident":
        before = b"32 if rows <= 128 else 56"
        assert src.count(before) == 1
        src = src.replace(before,b"32 if rows == 64 else 56")
        spec = json.loads(identity)
        spec["source_sha256"] = sha256(src).hexdigest()
        identity = json.dumps(spec,indent=2).encode()
    return src, identity

def resident_bf(ir, split):
    # Two independent rows. Stage four fragments in distinct slots, overlap
    # reduction of each head with DMA, and share only the partial register tile.
    assert sha256(ir.encode()).hexdigest()=="744aaec57dfd790b5cbe92830ab1ef8ab721c286d3cff924366c4c10ef6b3f57"
    pre = ir[:ir.index("  %active =")]
    pre = pre.replace("%next, 49152",f"%next, {split}").replace("%next, 16384",f"%next, {65536-split}")
    assert pre.count(f"%next, {split}")== (2 if split==32768 else 1)
    seq = ["  %base = shl i64 %bid, 17", "  %write = shl i64 %bid, 2",
           f"  %outcfg = add i64 0, {(1<<58)|(4<<25)|16}",
           f"  %outstride = add i64 0, {(4<<40)|4}"]
    for i in range(4):
        n = split if i%2==0 else 65536-split
        pos = i//2*65536+(i%2)*split
        seq += [f"  %at{i} = add i64 %base, {pos}",
                f"  %gm{i} = getelementptr i8, {GM} %0, i64 %at{i}",
                f"  %ub{i} = inttoptr i64 {pos} to {UB}",
                f"  call void @llvm.hivm.MOV.OUT.TO.UB.ALIGN.V2.f16.DV({UB} %ub{i}, {GM} %gm{i}, i64 {(4<<60)|(1<<58)|(n<<25)|16}, i64 {(n<<40)|n})",
                f"  call void @llvm.hivm.SET.FLAG.IMM(i64 4, i64 1, i64 {i})"]
    for i in range(4):
        name, dst = ("part",197120) if i%2==0 else ("last",196608+(i//2)*2)
        seq += [f"  call void @llvm.hivm.WAIT.FLAG.IMM(i64 4, i64 1, i64 {i})",
                f"  %dst{i} = inttoptr i64 {dst} to {UB}",
                f"  call ptc_simdvf void @ot_{name}({UB} %ub{i}, {UB} %dst{i})"]
    return pre + "\n".join(seq) + "\n" + ir[ir.index("  call void @llvm.hivm.SET.FLAG.IMM(i64 1, i64 5,"):]

def resident_fp(ir, blocks):
    # Four input planes. Keep their events and UB allocation, spread long
    # row groups among the short ones, and perform ONE contiguous store.
    assert sha256(ir.encode()).hexdigest()=="daa4cd3838df7eca0adca89cf1707b4e68782565b54a3ce3c4518ada59e28f20"
    a = ir.index("  %active =")
    b = ir.index("  %start0 =")
    lo = 128//blocks
    code = [f"  %active = icmp ult i64 %bid, {blocks}",
            "  br i1 %active, label %allocate, label %done", "allocate:",
            "  %left = shl i64 %bid, 7","  %right = add i64 %left, 128",
            f"  %start = udiv i64 %left, {blocks}", f"  %stop = udiv i64 %right, {blocks}",
            "  %batch = sub i64 %stop, %start", f"  %wide = icmp ugt i64 %batch, {lo}",
            "  %base = shl i64 %start, 13", "  %write = shl i64 %start, 1"]
    for name,size in (("read",8192),("out",2)):
        x,y = (lo+1)*size,lo*size
        assert x<=40960
        code += [f"  %{name}cfg = select i1 %wide, i64 {(1<<58)|(x<<25)|16}, i64 {(1<<58)|(y<<25)|16}",
                 f"  %{name}stride = select i1 %wide, i64 {(x<<40)|x}, i64 {(y<<40)|y}"]
    return ir[:a] + "\n".join(code)+"\n"+ir[b:]

def lower(ir,graph,mode):
    sig = sha256(graph).hexdigest()
    out, stats = previous(ir,graph,"divide")
    short, _, middle = mode.partition("_")
    assert short in ("divide","resident","trim","single16","pipe8","panel8")
    if short in ("panel8","pipe8"):
        middle = short
    if sig in (LONG,PLANES):
        if short=="single16":
            out = small8.transform(out,sig==LONG)
            stats["dma"] = 5 if sig==LONG else 0
        elif short in ("resident","trim"):
            if sig==LONG:
                out = resident_bf(out,32768 if short=="resident" else 57344)
                stats["dma"] = 0
            else:
                out = resident_fp(out,56 if short=="resident" else 28)
    if sig in (HBF,HFP) and middle:
        out = medium8.transform(out, middle)
        stats["dma"] = 0
    return out, stats
