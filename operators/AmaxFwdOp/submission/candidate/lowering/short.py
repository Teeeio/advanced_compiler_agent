"""Static OpenTileIR max reductions, fused after OpenTileAS tile-translate.

Only accepts the exact, reviewed balanced16 subgraphs (including the
pointer math, store, FP type, NaN contract and 9579 target). No launch changes.
"""
from hashlib import sha256
import re

LONG = "f14ed6584ddebc7b4af2b1f34603e6f2f130d82cc7430836f2748aa84795e977"
PLANES = "fa97259248a0a9a9590c4be4cd758bcacf95b4d9bc5b037e3666341e5ac44a38"
HBF = "da0b648dd32a0de351c235b698aab05f261a81f36e0aff55b203733875cae5f4"
HFP = "014c658b9fe35b286068785d6d42cda452f5a161c12ec4ff0d47ea059745ab79"
UB, GM = "ptr addrspace(6)", "ptr addrspace(1)"
P, I = "<256 x i1>", "<128 x i16>"


def transform(ll, graph, *, hidden=False, groups=0, phase=False, split=False):
    sig = sha256(graph).hexdigest()
    if sig not in ((HBF,HFP) if hidden else (LONG,PLANES)):
        return ll, 0
    bf = sig in (LONG,HBF)
    typ, fmt = ("<128 x bfloat>", "v128bf16") if bf else ("<128 x half>", "v128f16")
    # Two independent rows, or four planes of four rows each.
    transfers, nrows, cols = (2, 1, 32768) if bf else (4, 4, 4096)
    if hidden:
        nrows, cols = "%count", 4096
        size = 65536
    elif groups:
        total = 64 if bf else 128
        low, extra_rows = divmod(total,groups)
        assert low == (2 if bf else 4) and 0 < extra_rows < groups <= 32
        if bf:
            transfers, size = 3, 65536
        else:
            nrows, size = "%count", 40960
    else:
        size = nrows * cols * 2
    output_bytes = 4 if bf else 8
    head = ll.index("define internal ptc_simdvf")
    entry = ll.index("define dso_local ptc_kernel void @_amax(")
    end = ll.index("\n}", entry) + 2
    original = ll[entry:end]
    assert original.startswith(f"define dso_local ptc_kernel void @_amax({GM} %0, {GM} %1, i32 %2, i32 %3, i32 %4)")
    assert ll.count("ptc_kernel void ") == 1 and 'target-cpu"="dav-c310-vec"' in ll
    assert "simd_vf_outlined" in ll.split("attributes #0 = ")[1].splitlines()[0]
    # Keep kernel ABI, hardware CTRL setup and sub-block predicate.
    preamble = original[:original.index("  br i1")]
    predicate = re.search(r"br i1 (%\d+), label %\d+, label %\d+", original)[1]
    assert "GET.SUBBLOCKID()" in preamble and "SET.CTRL(" in preamble
    declarations = {}

    def intrinsic(ret, name, *args):
        types = ", ".join(arg.rsplit(" ", 1)[0] for arg in args)
        declarations[name] = f"declare {ret} @llvm.hivm.{name}({types})"
        return f"call {ret} @llvm.hivm.{name}({', '.join(args)})"

    def vf(stage, cols=cols):
        # 4 independent accumulators. No FP32 expansion of the source tile.
        count = ", i64 %count" if nrows == "%count" else ""
        code = [f"define internal ptc_simdvf void @ot_{stage}({UB} %src, {UB} %dst{count}) #0 {{",
                "entry:", "  %mask = " + intrinsic(P, "pset.b16", "i32 0"),
                "  %one = " + intrinsic(P, "pset.b16", "i32 2"),
                "  br label %row", "row:",
                "  %r = phi i64 [ 0, %entry ], [ %nr, %finish ]",
                f"  %off = mul i64 %r, {cols*2}", f"  %base = getelementptr i8, {UB} %src, i64 %off"]

        def op(var, ret, name, *args):
            code.append("  " + (var+" = " if var else "") + intrinsic(ret, name, *args))

        def load(var, addr, offset):
            code.append(f"  {var}Ptr = getelementptr i8, {UB} {addr}, i64 {offset}")
            op(var, typ, "vldsx1."+fmt, UB+" "+var+"Ptr", "i32 0", "i32 0", "i32 0")

        def combine(var, x, y):
            op(var, typ, "vmax.s.x."+fmt, typ+" "+x, typ+" "+y, P+" %mask")

        for i in range(4):
            load(f"%first{i}", "%base", i * 256)
        code += ["  br label %loop", "loop:",
                 "  %pos = phi i64 [ 1024, %row ], [ %next, %loop ]"]
        for i in range(4):
            code.append(f"  %a{i} = phi {typ} [ %first{i}, %row ], [ %v{i}, %loop ]")
        code.append(f"  %tile = getelementptr i8, {UB} %base, i64 %pos")
        for i in range(4):
            load(f"%x{i}", "%tile", i * 256)
        for i in range(4):
            combine(f"%v{i}", f"%a{i}", f"%x{i}")
        code += ["  %next = add i64 %pos, 1024", f"  %more = icmp ult i64 %next, {cols*2}",
                 "  br i1 %more, label %loop, label %finish", "finish:"]
        combine("%lo", "%v0", "%v2")
        combine("%hi", "%v1", "%v3")
        combine("%peak", "%lo", "%hi")
        if stage == "part":
            out, step, dist, mask = "%peak", 256, 1, "%mask"
        else:
            peak = "%peak"
            if stage=="last":
                code.append(f"  %prevptr = inttoptr i64 197120 to {UB}")
                load("%prev", "%prevptr", 0)
                combine("%together", peak, "%prev")
                peak = "%together"
            if stage == "merge":
                code.append("  %slice = mul i64 %r, 256")
                for i in range(3):
                    partial = 163840 + 1280*i if groups else 131072 + 1024*i
                    code.append(f"  %row{i} = inttoptr i64 {partial} to {UB}")
                    load(f"%part{i}", f"%row{i}", "%slice")
                    combine(f"%join{i}", peak, f"%part{i}")
                    peak = f"%join{i}"
            # Signed i16 order key maps negative magnitudes in reverse order.
            # Both signs of NaN compare above +Inf. Restore the winning bits.
            code.append(f"  %raw = bitcast {typ} {peak} to {I}")
            op("%bits", I, "vbr.v128s16", "i16 32767")
            op("%neg", P, "vcmps.lt.s.z.v128i16", I+" %raw", "i16 0", P+" %mask")
            op("%rev", I, "vxor.x.v128i16", I+" %raw", I+" %bits", P+" %mask")
            op("%ord", I, "vsel.v128i16", I+" %rev", I+" %raw", P+" %neg")
            op("%abs", I, "vand.x.v128i16", I+" %raw", I+" %bits", P+" %mask")
            op("%nan", P, "vcmps.ge.s.z.v128i16", I+" %abs", "i16 "+str(32641 if bf else 31745), P+" %mask")
            op("%keys", I, "vsel.v128i16", I+" %bits", I+" %ord", P+" %nan")
            op("%top", I, "vcmax.s.x.v128i16", I+" %keys", P+" %mask")
            op("%sign", P, "vcmps.lt.s.z.v128i16", I+" %top", "i16 0", P+" %mask")
            op("%inv", I, "vxor.x.v128i16", I+" %top", I+" %bits", P+" %mask")
            op("%result", I, "vsel.v128i16", I+" %inv", I+" %top", P+" %sign")
            code.append(f"  %value = bitcast {I} %result to {typ}")
            out, step, dist, mask = "%value", 2, 4, "%one"
        code += [f"  %write = mul i64 %r, {step}", f"  %addr = getelementptr i8, {UB} %dst, i64 %write"]
        op("", "void", "vstsx1."+fmt, typ+" "+out, UB+" %addr", "i32 0", f"i32 {dist}", "i32 0", P+" "+mask)
        code += ["  %nr = add i64 %r, 1", f"  %again = icmp ult i64 %nr, {nrows}",
                 "  br i1 %again, label %row, label %exit", "exit:", "  ret void", "}"]
        return "\n".join(code)

    body = [preamble.rstrip(), f"  br i1 {predicate}, label %issue, label %done", "issue:",
            "  %bid = call i64 @llvm.hivm.GET.BLOCK.IDX()",
            f"  %base = mul i64 %bid, {131072 if bf else 32768}"]
    def signal(op, src, dst, slot):
        body.append("  "+intrinsic("void", op+".FLAG.IMM", f"i64 {src}", f"i64 {dst}", f"i64 {slot}"))

    if hidden:
        # 32 cores own 37 rows, 24 own 36. Start with the 4/5-row fringe,
        # then pipeline four 8-row loads. Reuse each buffer only after V -> MTE2.
        functions = vf("hidden")
        body[-1:] = [
            "  %wide = icmp ult i64 %bid, 32",
            "  %extra = select i1 %wide, i64 %bid, i64 32",
            "  %mul = mul i64 %bid, 36",
            "  %start = add i64 %mul, %extra",
            "  %fringe = select i1 %wide, i64 5, i64 4",
            "  %base = shl i64 %start, 13",
            "  %write = shl i64 %start, 1"]
        def cfg(n):
            return (1<<58)|(n<<25)|16
        def stride(n):
            return (n<<40)|n
        body += [f"  %cfg = select i1 %wide, i64 {cfg(40960)}, i64 {cfg(32768)}",
                 f"  %stride = select i1 %wide, i64 {stride(40960)}, i64 {stride(32768)}",
                 f"  %outcfg = select i1 %wide, i64 {cfg(74)}, i64 {cfg(72)}",
                 f"  %outstride = select i1 %wide, i64 {stride(74)}, i64 {stride(72)}"]
        # Keep the 32 regular rows at the start of the output, the fringe at its end.
        def issue(i):
            slot = i % 3
            if i >= 3:
                signal("WAIT",1,4,slot)
            src = 32 if i==0 else (i-1)*8
            body.extend([f"  %offset{i} = add i64 %base, {src*8192}",
                         f"  %gm{i} = getelementptr i8, {GM} %0, i64 %offset{i}",
                         f"  %ub{i} = inttoptr i64 {slot*65536} to {UB}"])
            body.append("  "+intrinsic("void","MOV.OUT.TO.UB.ALIGN.V2.f16.DV",UB+f" %ub{i}",GM+f" %gm{i}",
                                        "i64 "+(str(cfg(65536)) if i else "%cfg"),
                                        "i64 "+(str(stride(65536)) if i else "%stride")))
            signal("SET",4,1,slot)
        for i in range(3):
            issue(i)
        for i in range(5):
            signal("WAIT",4,1,i%3)
            offset = 64 if not i else (i-1)*16
            rows = "%fringe" if not i else "8"
            body += [f"  %dest{i} = inttoptr i64 {196608+offset} to {UB}",
                     f"  call ptc_simdvf void @ot_hidden({UB} %ub{i}, {UB} %dest{i}, i64 {rows})"]
            if i<2:
                signal("SET",1,4,i)
                issue(i+3)
        signal("SET",1,5,0)
        signal("WAIT",1,5,0)
        body += [f"  %output = getelementptr i8, {GM} %1, i64 %write",
                 f"  %results = inttoptr i64 196608 to {UB}",
                 "  "+intrinsic("void","MOV.UB.TO.OUT.ALIGN.V2.DV",GM+" %output",UB+" %results",
                                 "i64 %outcfg","i64 %outstride"),
                 "  "+intrinsic("void","BARRIER","i64 6"),
                 "  br label %done","done:","  ret void","}"]
        extra = [d for name,d in declarations.items() if f"@llvm.hivm.{name}(" not in ll[end:]]
        return ll[:head] + functions + "\n\n" + "\n".join(body+extra) + ll[end:], 1

    functions = vf("row") if bf else vf("part")+"\n\n"+vf("merge")
    if split:
        assert groups and bf
        functions += "\n\n"+vf("part",24576)+"\n\n"+vf("last",8192)
    if groups:
        body[-1:] = [
            f"  %active = icmp ult i64 %bid, {groups}",
            "  br i1 %active, label %allocate, label %done","allocate:",
            f"  %wide = icmp ult i64 %bid, {extra_rows}",
            f"  %extra = select i1 %wide, i64 %bid, i64 {extra_rows}",
            f"  %batch = select i1 %wide, i64 {low+1}, i64 {low}",
            f"  %mul = mul i64 %bid, {low}",
            "  %start = add i64 %mul, %extra",
            f"  %base = shl i64 %start, {16 if bf else 13}",
            "  %write = shl i64 %start, 1"]
        for label,a,b in (("read",40960,32768),("out",2*(low+1),2*low)):
            if label=="read" and bf:
                continue
            body += [f"  %{label}cfg = select i1 %wide, i64 {(1<<58)|(a<<25)|16}, i64 {(1<<58)|(b<<25)|16}",
                     f"  %{label}stride = select i1 %wide, i64 {(a<<40)|a}, i64 {(b<<40)|b}"]
    if phase:
        assert groups and not bf
        body += ["  %lane = and i64 %bid, 3",
                 f"  %lanecfg = select i1 %wide, i64 {(1<<58)|(512<<25)|(20<<4)}, i64 {(1<<58)|(512<<25)|(16<<4)}"]
        for j in range(4):
            body += [f"  %phase{j} = xor i64 %lane, {j}",
                     f"  %off{j} = shl i64 %phase{j}, 9"]
    for i in range(transfers):
        if groups and bf and i==2:
            body += ["  br i1 %wide, label %fetch_third, label %reduce","fetch_third:"]
            if split:
                for slot,off,n in ((2,131072,49152),(3,180224,16384)):
                    body += [f"  %piece{slot} = add i64 %base, {off}",
                             f"  %source{slot} = getelementptr i8, {GM} %0, i64 %piece{slot}",
                             f"  %buffer{slot} = inttoptr i64 {off} to {UB}",
                             "  "+intrinsic("void","MOV.OUT.TO.UB.ALIGN.V2.f16.DV",
                                             UB+f" %buffer{slot}",GM+f" %source{slot}",
                                             f"i64 {(1<<58)|(n<<25)|16}",f"i64 {(n<<40)|n}")]
                    signal("SET",4,1,slot)
                continue
        body += [f"  %start{i} = add i64 %base, {i*(65536 if bf else 1048576)}",
                 f"  %gm{i} = getelementptr i8, {GM} %0, i64 %start{i}",
                 f"  %ub{i} = inttoptr i64 {size*i} to {UB}"]
        config = ("i64 %readcfg","i64 %readstride") if groups and not bf else (
            f"i64 {(1<<58)|(size<<25)|16}", f"i64 {(size<<40)|size}")
        if phase:
            for j in range(4):
                body += [f"  %src{i}_{j} = getelementptr i8, {GM} %gm{i}, i64 %off{j}",
                         f"  %dst{i}_{j} = getelementptr i8, {UB} %ub{i}, i64 %off{j}",
                         "  "+intrinsic("void", "MOV.OUT.TO.UB.ALIGN.V2.f16.DV", UB+f" %dst{i}_{j}",
                                       GM+f" %src{i}_{j}","i64 %lanecfg",f"i64 {(2048<<40)|2048}")]
        else:
            body.append("  "+intrinsic("void", "MOV.OUT.TO.UB.ALIGN.V2.f16.DV", UB+f" %ub{i}", GM+f" %gm{i}",*config))
        signal("SET", 4, 1, i)
    if groups and bf:
        body += ["  br label %reduce","reduce:"]
    for i in range(transfers):
        stage = "row" if bf else "merge" if i==3 else "part"
        # Match 9579's consecutive outlined VFs. PIPE_V barrier is unsupported.
        if groups and bf and i==2:
            body += ["  br i1 %wide, label %third, label %store","third:",
                     f"  %thirdptr = inttoptr i64 131072 to {UB}"]
            if split:
                signal("WAIT",4,1,2)
                body += [f"  %summary = inttoptr i64 197120 to {UB}",
                         f"  call ptc_simdvf void @ot_part({UB} %thirdptr, {UB} %summary)"]
                signal("WAIT",4,1,3)
                body += [f"  %endptr = inttoptr i64 180224 to {UB}",
                         f"  %out2 = inttoptr i64 196612 to {UB}",
                         f"  call ptc_simdvf void @ot_last({UB} %endptr, {UB} %out2)"]
                continue
        signal("WAIT", 4, 1, i)
        dest = 135168 + 2*i if bf else 131072 + i*1024 if i<3 else 135168
        if groups:
            dest = 196608 + 2*i if bf else 163840 + i*1280 if i<3 else 196608
        ptr = "%thirdptr" if groups and bf and i==2 else f"%ub{i}"
        count = ", i64 %batch" if groups and not bf else ""
        body += [f"  %dest{i} = inttoptr i64 {dest} to {UB}",
                 f"  call ptc_simdvf void @ot_{stage}({UB} {ptr}, {UB} %dest{i}{count})"]
    if groups and bf:
        body += ["  br label %store","store:"]
    signal("SET", 1, 5, 0)
    signal("WAIT", 1, 5, 0)
    if not groups:
        body.append(f"  %write = mul i64 %bid, {output_bytes}")
    config = ("i64 %outcfg","i64 %outstride") if groups else (
        f"i64 {(1<<58)|(output_bytes<<25)|16}", f"i64 {(output_bytes<<40)|output_bytes}")
    body += [f"  %output = getelementptr i8, {GM} %1, i64 %write",
             f"  %results = inttoptr i64 {196608 if groups else 135168} to {UB}",
             "  "+intrinsic("void", "MOV.UB.TO.OUT.ALIGN.V2.DV", GM+" %output", UB+" %results",
                             *config),
             "  "+intrinsic("void", "BARRIER", "i64 6"),
             "  br label %done", "done:", "  ret void", "}"]
    extra = [d for name,d in declarations.items() if f"@llvm.hivm.{name}(" not in ll[end:]]
    return ll[:head] + functions + "\n\n" + "\n".join(body+extra) + ll[end:], 1
