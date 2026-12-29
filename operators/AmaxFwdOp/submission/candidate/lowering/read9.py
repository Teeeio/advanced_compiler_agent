"""Input-only schedules for the two audited R8 pipe8 short Amax graphs."""
from hashlib import sha256


def transform(ir, bf, mode):
    sig = ("744aaec57dfd790b5cbe92830ab1ef8ab721c286d3cff924366c4c10ef6b3f57"
           if bf else "daa4cd3838df7eca0adca89cf1707b4e68782565b54a3ce3c4518ada59e28f20")
    if sha256(ir.encode()).hexdigest() != sig:
        raise ValueError("read9 requires the short pipe8 graph")

    if mode == "fast9":
        # Adjacent blocks serve opposite output panels. Slot 12 in the FP16
        # panel starts at row 60, so even the short final block starts at 5*slot.
        a = ir.index("  %slot =")
        b = ir.index("  %base = shl", a)
        lead = ["  %slot = lshr i64 %bid, 1",
                "  %panel = and i64 %bid, 1",
                f"  %skip = shl i64 %panel, {5 if bf else 6}"]
        if bf:
            lead += ir[ir.index("  %wide =", a):b].splitlines()
        else:
            lead += ["  %first = mul i64 %slot, 5",
                     "  %start = add i64 %first, %skip",
                     "  %wide = icmp ult i64 %slot, 12",
                     "  %batch = select i1 %wide, i64 5, i64 4"]
        ir = ir[:a] + "\n".join(lead) + "\n" + ir[b:]
        # Postpone unrelated scalar output fields until after the input issues.
        lines = ir.splitlines(keepends=True)
        fields = [s for s in lines if s.startswith(("  %write = shl","  %outcfg =","  %outstride ="))]
        pos = lines.index("  call void @llvm.hivm.WAIT.FLAG.IMM(i64 4, i64 1, i64 0)\n")
        return "".join([s for s in lines[:pos] if s not in fields]+fields+lines[pos:])

    if mode not in ("lane9", "sweep9"):
        raise ValueError(mode)
    # Preserve the four MTE2->V events and all consumer pointers in the
    # original lowering, including the conditional BF16 third row.
    common = (4 << 60) | (1 << 58)
    move = "  call void @llvm.hivm.MOV.OUT.TO.UB.ALIGN.V2.f16.DV"
    setup = []
    if mode == "lane9":
        setup += ["  %phase = and i64 %bid, 1", "  %off0 = shl i64 %phase, 9",
                  "  %off1 = xor i64 %off0, 512"]
        if not bf:
            setup += [f"  %paircfg = select i1 %wide, i64 {common|(512<<25)|(40<<4)}, i64 {common|(512<<25)|(32<<4)}"]
    else:
        setup += ["  %phase = and i64 %bid, 7", "  %sector = add i64 %phase, 1",
                  "  %cut = shl i64 %sector, 9", "  %length = shl i64 %cut, 25",
                  f"  %head = or i64 %length, {common|16}"]
        if not bf:
            setup += [f"  %whole = or i64 %readcfg, {4<<60}",
                      "  %rest = sub i64 %whole, %length"]
    for i, n in enumerate((65536,65536,49152,16384)):
        g, u = (("%source","%buffer") if bf and i>=2 else ("%gm","%ub"))
        a = ir.index(f"  %ot.dma.{i}.index =" if bf else f"  %l2hint{i+1} =")
        b = ir.index("  call void @llvm.hivm.SET.FLAG.IMM(",a)
        code = setup.copy() if i==0 else []
        if mode == "lane9":
            # Each two-sector burst pair restores its natural UB offsets.
            desc = common | (512 << 25) | ((n//1024) << 4) if bf else "%paircfg"
            parts = [("%off0",desc),("%off1",desc)]
            step = 1024
        else:
            # Read suffix then prefix of the entire contiguous stage. A single
            # burst in each command; the stride never advances the address.
            if bf:
                code.append(f"  %rest{i} = sub i64 {common|(n<<25)|16}, %length")
            parts = [("%cut", f"%rest{i}" if bf else "%rest"),("0","%head")]
            step = n if bf else 40960
        for j,(off,cfg) in enumerate(parts):
            code += [f"  %ud{i}{j} = getelementptr i8, ptr addrspace(6) {u}{i}, i64 {off}",
                     f"  %gd{i}{j} = getelementptr i8, ptr addrspace(1) {g}{i}, i64 {off}",
                     f"{move}(ptr addrspace(6) %ud{i}{j}, ptr addrspace(1) %gd{i}{j}, i64 {cfg}, i64 {(step<<40)|step})"]
        ir = ir[:a]+"\n".join(code)+"\n"+ir[b:]
    return ir
