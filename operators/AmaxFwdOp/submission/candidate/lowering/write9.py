"""Short contiguous Amax outputs. Input is the exact pipe8 LLVM module."""
from hashlib import sha256
import re


def transform(ir, bf, mode):
    expected = ("744aaec57dfd790b5cbe92830ab1ef8ab721c286d3cff924366c4c10ef6b3f57"
                if bf else "daa4cd3838df7eca0adca89cf1707b4e68782565b54a3ce3c4518ada59e28f20")
    if sha256(ir.encode()).hexdigest() != expected or mode not in ("line9", "wave9", "lead9"):
        raise ValueError("expected pipe8 short kernel and known writeback schedule")
    if mode == "lead9":
        return _early(ir, bf)

    # line9 assigns exactly 16 consecutive outputs per 32-byte group:
    # 2+2+3+3+3+3 (BF16) or 4+6+6 (FP16). Start the shortest first.
    # wave9 alternates pairs of writers across two equal output halves.
    # In each half 3 short, 4 medium, 7 long blocks produce 32 or 64 rows.
    line = mode == "line9"
    groups = 4 if bf else 8
    scale = 1 if bf else 2
    code = [f"  %active = icmp ult i64 %bid, {24 if line else 28}",
            "  br i1 %active, label %allocate, label %done", "allocate:"]
    if line:
        code += [f"  %panel = urem i64 %bid, {groups}",
                 f"  %slot = udiv i64 %bid, {groups}",
                 "  %skip = shl i64 %panel, 4",
                 f"  %wide = icmp uge i64 %slot, {2 if bf else 1}",
                 f"  %batch = select i1 %wide, i64 {3*scale}, i64 {2*scale}",
                 f"  %regular = mul i64 %slot, {3*scale}",
                 "  %late = sub i64 %regular, 2",
                 f"  %early = mul i64 %slot, {2*scale}",
                 "  %first = select i1 %wide, i64 %late, i64 %early"]
    else:
        code += ["  %pair = lshr i64 %bid, 1",
                 "  %panel = and i64 %pair, 1",
                 "  %even = and i64 %pair, 14",
                 "  %odd = and i64 %bid, 1",
                 "  %slot = add i64 %even, %odd",
                 f"  %skip = mul i64 %panel, {32*scale}",
                 "  %tiny = icmp ult i64 %slot, 3",
                 "  %wide = icmp uge i64 %slot, 7",
                 f"  %nonwide = select i1 %tiny, i64 {scale}, i64 {2*scale}",
                 f"  %batch = select i1 %wide, i64 {3*scale}, i64 %nonwide",
                 f"  %early = mul i64 %slot, {scale}",
                 f"  %twice = mul i64 %slot, {2*scale}",
                 f"  %mid = sub i64 %twice, {3*scale}",
                 f"  %thrice = mul i64 %slot, {3*scale}",
                 f"  %late = sub i64 %thrice, {10*scale}",
                 "  %before = select i1 %tiny, i64 %early, i64 %mid",
                 "  %first = select i1 %wide, i64 %late, i64 %before"]
    code += ["  %start = add i64 %first, %skip",
             f"  %base = shl i64 %start, {16 if bf else 13}",
             "  %write = shl i64 %start, 1"]
    for name, size in ([("out", 2)] if bf else [("read", 8192), ("out", 2)]):
        # One dense burst. Both source and destination use the exact extent.
        code += [f"  %{name}len = mul i64 %batch, {size}",
                 f"  %{name}bits = shl i64 %{name}len, 25",
                 f"  %{name}cfg = or i64 %{name}bits, {(1<<58)|16}",
                 f"  %{name}dst = shl i64 %{name}len, 40",
                 f"  %{name}stride = or i64 %{name}dst, %{name}len"]
    ir = ir[:ir.index("  %active =")] + "\n".join(code) + "\n" + ir[ir.index("  %start0 ="):]
    if not bf:
        # Four 48 KiB input slots. Keep three 6-row partials above the result.
        loc = {i*40960:i*49152 for i in range(1,4)}
        loc.update({163840+i*1280:197120+i*1536 for i in range(3)})
        return re.sub(r"inttoptr i64 (\d+) to ptr addrspace\(6\)",
                      lambda m:f"inttoptr i64 {loc.get(int(m[1]),int(m[1]))} to ptr addrspace(6)", ir)
    if not line:
        # A single-row writer must neither fetch nor wait for row 2.
        second = ir.index("  %start1 =")
        reduce = ir.index("reduce:\n")
        after = ir.index("\n", ir.index("  call ptc_simdvf void @ot_row(",reduce))
        ir = (ir[:second] + "  br i1 %tiny, label %one_row, label %more_rows\n"
              "one_row:\n" + ir[reduce+8:after].replace("%dest0", "%solo") +
              "\n  br label %store\nmore_rows:\n" + ir[second:])
    return ir


def _early(ir, bf):
    # Hand off two completed results to MTE3 while V processes the suffix.
    # Distinct aligned sources avoid reusing a UB line under an in-flight DMA.
    send = ir[ir.index("  call void @llvm.hivm.SET.FLAG.IMM(i64 1, i64 5,"):
              ir.index("  call void @llvm.hivm.BARRIER(i64 6)")]
    head = send.replace("%outcfg",str((1<<58)|(4<<25)|16)).replace("%outstride",str((4<<40)|4))
    tail = (send.replace("%output", "%trailing").replace("%results", "%remaining")
            .replace("196608", "196640").replace("%write", "%late_offset")
            .replace("i64 5, i64 0)", "i64 5, i64 1)"))
    tail = "  %late_offset = add i64 %write, 4\n" + tail
    drain = "drain:\n" + ir[ir.index("  call void @llvm.hivm.BARRIER(i64 6)"):]
    if bf:
        prefix = ir[:ir.index("  br i1 %wide, label %third")]
        last = ir[ir.index("\nthird:\n")+1:ir.index("  br label %store")]
        tail = tail.replace("%outcfg",str((1<<58)|(2<<25)|16)).replace("%outstride",str((2<<40)|2))
        return (prefix + head + "  br i1 %wide, label %third, label %drain\n" +
                last.replace("196612","196640") + tail + "  br label %drain\n" + drain)

    # Plane 3 is the final operand. Signal the first two rows separately.
    prefix = ir[:ir.index("define internal ptc_simdvf void @ot_merge")]
    end = ir.index("define dso_local")
    merge = ir[len(prefix):end].replace("i64 %count) #0", "i64 %count, i64 %begin) #0")
    merge = merge.replace("[ 0, %entry ]", "[ %begin, %entry ]").replace(
        "%write = mul i64 %r, 2", "%index = sub i64 %r, %begin\n  %write = mul i64 %index, 2")
    first = ir[end:ir.index("  %l2hint4 =")]
    body = ir[ir.index("  call void @llvm.hivm.WAIT.FLAG.IMM(i64 4, i64 1, i64 0)"):
              ir.index("  call ptc_simdvf void @ot_merge(")]
    code = []
    for i, size in enumerate((16384, None)):
        if size:
            cfg = (4<<60)|(1<<58)|(size<<25)|16
            stride = (size<<40)|size
        else:
            code += ["  %gm4 = getelementptr i8, ptr addrspace(1) %gm3, i64 16384",
                     "  %ub4 = getelementptr i8, ptr addrspace(6) %ub3, i64 16384",
                     f"  %cfg4 = select i1 %wide, i64 {(4<<60)|(1<<58)|(24576<<25)|16}, i64 {cfg}",
                     f"  %stride4 = select i1 %wide, i64 {(24576<<40)|24576}, i64 {stride}"]
            cfg, stride = "%cfg4", "%stride4"
        code += [f"  call void @llvm.hivm.MOV.OUT.TO.UB.ALIGN.V2.f16.DV(ptr addrspace(6) %ub{i+3}, ptr addrspace(1) %gm{i+3}, i64 {cfg}, i64 {stride})",
                 f"  call void @llvm.hivm.SET.FLAG.IMM(i64 4, i64 1, i64 {i+3})"]
    code += [body.rstrip(),
             "  call ptc_simdvf void @ot_merge(ptr addrspace(6) %ub3, ptr addrspace(6) %dest3, i64 2, i64 0)",
             head.rstrip(),
             "  call void @llvm.hivm.WAIT.FLAG.IMM(i64 4, i64 1, i64 4)",
             "  %dest4 = inttoptr i64 196640 to ptr addrspace(6)",
             "  call ptc_simdvf void @ot_merge(ptr addrspace(6) %ub3, ptr addrspace(6) %dest4, i64 %batch, i64 2)",
             f"  %tailcfg = select i1 %wide, i64 {(1<<58)|(6<<25)|16}, i64 {(1<<58)|(4<<25)|16}",
             f"  %tailstride = select i1 %wide, i64 {(6<<40)|6}, i64 {(4<<40)|4}",
             tail.replace("%outcfg","%tailcfg").replace("%outstride","%tailstride").rstrip(),
             "  br label %drain"]
    return prefix + merge + first + "\n".join(code) + "\n" + drain
