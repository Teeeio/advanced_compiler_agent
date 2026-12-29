"""Post-translation experiments scoped to the reviewed Amax OpenTileIR graphs."""
from hashlib import sha256
from pathlib import Path
import re
import sys

here = Path(__file__).resolve().parent
if (here/"legacy.py").is_file():
    from legacy import lower as r5
else:
    sys.path.insert(0,str(here.parent/"r5"))
    from emit import lower as r5
from short import LONG, PLANES, UB, GM
import ticks

BARRIER = "  call void @llvm.hivm.BARRIER(i64 6)"
MOV = "  call void @llvm.hivm.MOV.OUT.TO.UB.ALIGN.V2.f16.DV"
WAIT = "  call void @llvm.hivm.WAIT.FLAG.IMM(i64 4, i64 1, i64 "
SET = WAIT.replace("WAIT","SET")


def divide(ir, bf, half=None):
    # Balance writers on both sides of a 512-byte boundary, without a second kernel.
    n=32 if bf else 64
    if half is None:
        half=12 if bf else 13
    small,extra=divmod(n,half)
    lo,hi = ir.index("  %active ="),ir.index("  %base = shl")
    return ir[:lo]+f"""  %active = icmp ult i64 %bid, {2*half}
  br i1 %active, label %allocate, label %done
allocate:
  %slot = urem i64 %bid, {half}
  %panel = udiv i64 %bid, {half}
  %skip = mul i64 %panel, {n}
  %wide = icmp ult i64 %slot, {extra}
  %extra = select i1 %wide, i64 %slot, i64 {extra}
  %batch = select i1 %wide, i64 {small+1}, i64 {small}
  %mul = mul i64 %slot, {small}
  %first = add i64 %mul, %extra
  %start = add i64 %first, %skip
""" + ir[hi:]


def compact(ir,bf,half):
    # Trade more rows per block for fewer writers per L2 sector.
    if bf:
        return divide(ir,True,11)
    ir=divide(ir,False,half)
    small=64//half
    high=small+1
    pitch=high*8192
    # Keep partial vectors and final scalars beyond all four input planes.
    slots={i*40960:i*pitch for i in range(4)}
    slots.update({163840+i*1280:4*pitch+i*high*256 for i in range(3)})
    slots[196608]=4*pitch+3*high*256
    assert slots[196608]+32<=253952
    ir=re.sub(r"inttoptr i64 (\d+) to ptr addrspace\(6\)",
              lambda m: f"inttoptr i64 {slots[int(m[1])]} to {UB}",ir)
    for tag,elem in (("read",8192),("out",2)):
        a,b=high*elem,small*elem
        for field,f in (("cfg",lambda n:(1<<58)|(n<<25)|16),("stride",lambda n:(n<<40)|n)):
            key=f"  %{tag}{field} = select i1 %wide, "
            i=ir.index(key)+len(key)
            ir=ir[:i]+f"i64 {f(a)}, i64 {f(b)}"+ir[ir.index("\n",i):]
    return ir


def gather(ir, bf, pieces):
    # Each transfer takes one vertical slice across all planes (FP16)
    # or the first two rows (BF16). Zero padding, fixed in-place UB strides.
    lo=ir.index("  %start0 =")
    hi=ir.index("  br i1 %wide, label %fetch_third" if bf else WAIT,lo)
    count, gmstride, ubstride = (2,65536,65536) if bf else (4,1048576,40960)
    code=[f"  %origin = getelementptr i8, {GM} %0, i64 %base"]
    for i in range(count):
        code.append(f"  %ub{i} = inttoptr i64 {i*ubstride} to {UB}")
    def cfg(size):
        return (4<<60)|(1<<58)|((size//pieces)<<25)|(count<<4)
    if bf:
        transfer=str(cfg(65536))
    else:
        transfer="%xcfg"
        code.append(f"  %xcfg = select i1 %wide, i64 {cfg(40960)}, i64 {cfg(32768)}")
    for j in range(pieces):
        if bf:
            offset=str(65536*j//pieces)
        else:
            offset=f"%cross{j}"
            code.append(f"  {offset} = select i1 %wide, i64 {40960*j//pieces}, i64 {32768*j//pieces}")
        code += [f"  %g{j} = getelementptr i8, {GM} %origin, i64 {offset}",
                 f"  %u{j} = inttoptr i64 {offset} to {UB}",
                 f"{MOV}({UB} %u{j}, {GM} %g{j}, i64 {transfer}, i64 {(ubstride<<40)|gmstride})"]
    # All consumers are downstream of the first wait. Do not leave unmatched events.
    rest=ir[hi:]
    for i in range(1,count):
        rest=rest.replace(f"{WAIT}{i})\n","")
    return ir[:lo]+"\n".join(code+[SET+"0)",""])+rest


def rotate(ir):
    # Amax over dim=(0,2) is invariant under a permutation of planes.
    # Each pair of reads covers every active row, with a shifted 512 B split.
    code=["  %nlines = shl i64 %batch, 4",
          f"  %ctl = or i64 %nlines, {(4<<60)|(1<<58)}",
          "  %seed = mul i64 %bid, 5"]
    for i in range(4):
        code += [f"  %p{i} = add i64 %bid, {i}",
                 f"  %pl{i} = and i64 %p{i}, 3",
                 f"  %base{i} = shl i64 %pl{i}, 20",
                 f"  %start{i} = add i64 %base, %base{i}",
                 f"  %gm{i} = getelementptr i8, {GM} %0, i64 %start{i}",
                 f"  %ub{i} = inttoptr i64 {i*40960} to {UB}",
                 f"  %at{i} = add i64 %seed, {3*i}",
                 f"  %mod{i} = urem i64 %at{i}, 15",
                 f"  %line{i} = add i64 %mod{i}, 1",
                 f"  %x{i} = shl i64 %line{i}, 9",
                 f"  %length{i} = shl i64 %x{i}, 25",
                 f"  %remain{i} = sub i64 {8192<<25}, %length{i}",
                 f"  %post{i} = or i64 %remain{i}, %ctl",
                 f"  %pre{i} = or i64 %length{i}, %ctl",
                 f"  %g{i} = getelementptr i8, {GM} %gm{i}, i64 %x{i}",
                 f"  %u{i} = getelementptr i8, {UB} %ub{i}, i64 %x{i}",
                 f"{MOV}({UB} %u{i}, {GM} %g{i}, i64 %post{i}, i64 {(8192<<40)|8192})",
                 f"{MOV}({UB} %ub{i}, {GM} %gm{i}, i64 %pre{i}, i64 {(8192<<40)|8192})",
                 SET+str(i)+")"]
    return ir[:ir.index("  %start0 =")]+"\n".join(code+[""])+ir[ir.index(WAIT):]


def uniform(ir,bf,early):
    # All 32 blocks now own exactly 128 KiB. No partial last block.
    a,b=ir.index("  %active ="),ir.index("  %base = shl")
    ir=ir[:a]+f"""  %wide = icmp ult i64 %bid, 0
  %batch = add i64 {2 if bf else 4}, 0
  %start = mul i64 %bid, {2 if bf else 4}
"""+ir[b:]
    if early and bf:
        # Reuse the 48+16 KiB stages on row 2, not the old row 3.
        ir=ir[:ir.index("  %start1 =")]+ir[ir.index("  %piece2 ="):]
        ir=ir.replace("  %piece2 = add i64 %base, 131072","  %piece2 = add i64 %base, 65536")
        ir=ir.replace("  %piece3 = add i64 %base, 180224","  %piece3 = add i64 %base, 114688")
        ir=ir[:ir.index(WAIT+"1)")]+ir[ir.index("  %thirdptr ="):]
        ir=ir.replace("  %out2 = inttoptr i64 196612","  %out2 = inttoptr i64 196610")
    if early and not bf:
        # Rotate plane order while preserving bursts and their own ready events.
        for i in range(4):
            x=f"  %start{i} = add i64 %base, {1048576*i}"
            assert ir.count(x)==1
            ir=ir.replace(x,f"""  %i{i} = add i64 %bid, {i}
  %p{i} = and i64 %i{i}, 3
  %z{i} = shl i64 %p{i}, 20
  %start{i} = add i64 %base, %z{i}""")
    return ir


def lower(ir, graph, mode):
    sig = sha256(graph).hexdigest()
    small = sig in (LONG,PLANES)
    bf = sig==LONG
    if mode.startswith("cut_"):
        assert small
        kind=mode[4:]
        out,stats = r5(ir,graph,"taillane")
        if kind in ("empty","bar","bar16"):
            start=out.index("define internal ptc_simdvf")
            header=out.index("define dso_local ptc_kernel void @_amax(")
            end=out.index("\n}",header)
            n={"empty":0,"bar":1,"bar16":16}[kind]
            out=out[:start]+out[header:out.index("\n",header)+1]+(BARRIER+"\n")*n+"  ret void"+out[end:]
        elif kind in ("flat","weave","seed"):
            # Diagnostic only. 8192 cache lines -> 16 x 147 + 40 x 146.
            # No VF, no writeback. All copies must drain before kernel exit.
            vf=out.index("define internal ptc_simdvf")
            kernel=out.index("define dso_local ptc_kernel void @_amax(")
            end=out.index("\n}",kernel)
            def cfg(lines):
                n,size=(lines,512) if kind=="weave" else (1,lines*512)
                return (4<<60)|(1<<58)|(size<<25)|(n<<4)
            step=512 if kind=="weave" else 146*512
            stride=(512<<40)|(56*512 if kind=="weave" else 512)
            n=1 if kind=="seed" else 146
            out=out[:vf]+out[kernel:out.index("  %active =",kernel)]+f"""  %wide = icmp ult i64 %bid, 16
  %extra = select i1 %wide, i64 %bid, i64 16
  %start = mul i64 %bid, {step}
  %pad = mul i64 %extra, {0 if kind=="weave" else 512}
  %base = add i64 %start, %pad
  %origin = getelementptr i8, {GM} %0, i64 %base
  %cfg = select i1 %wide, i64 {cfg(n if kind=="seed" else n+1)}, i64 {cfg(n)}
{MOV}({UB} null, {GM} %origin, i64 %cfg, i64 {stride})
{BARRIER}
  br label %done
done:
  ret void"""+out[end:]
        elif kind=="ticks":
            out=ticks.transform(out)
        elif kind in ("trace","split"):
            if kind=="split":
                out=divide(out,bf)
            offset=(448 if bf else 384) if kind=="split" else 0
            out=ticks.trace(out,offset)
        else:
            stage,variant=kind.split("_",1)
            assert stage in ("read","reduce")
            out,stats=lower(ir,graph,variant)
            omit = ["@llvm.hivm.MOV.UB.TO.OUT.",".FLAG.IMM(i64 1, i64 5,"]
            if stage=="read":
                omit.append("call ptc_simdvf")
            out="".join(s for s in out.splitlines(keepends=True)
                        if not ("call " in s and any(k in s for k in omit)))
        return out,stats
    assert mode in ("taillane","offset","divide","burst","slices","planes","ndplanes","rotate","uniform","early","compact22","compact20")
    out,stats=r5(ir,graph,"taillane")
    if small and mode in ("compact22","compact20"):
        return compact(out,bf,11 if mode=="compact22" else 10),stats
    if small and mode in ("uniform","early"):
        return uniform(out,bf,mode=="early"),stats
    if small and mode not in ("taillane","offset"):
        if mode=="ndplanes" and not bf:
            import nd
            out=nd.transform(out)
        out=divide(out,bf)
        if mode in ("burst","slices") or (mode=="planes" and not bf):
            out=gather(out,bf,4 if mode=="slices" else 1)
        if mode=="rotate" and not bf:
            out=rotate(out)
    return out,stats
