"""R8 2048x4096 FP16 and BF16: prefetch 29/30 rows, then drain 4+2+1."""
from hashlib import sha256


def transform(ir, mode):
    # Match the two reviewed R7 divide modules. Preserve the VF, launch
    # contract, CTRL state, output transfer, and complete kernel drain.
    assert sha256(ir.encode()).hexdigest() in {
        "c3c36564bf7c302214a0d35ee4fdff622d2d710719b9ab57aea802b4297466b6",
        "e6e4c39faa3b73ce22c87cddbdbb3246afce370f766043a4cf80c688519bce2e",
    }
    assert mode in ("pipe8", "panel8")
    start = ir.index("  %wide = icmp ult i64 %bid, 32")
    end = ir.index("  call void @llvm.hivm.SET.FLAG.IMM(i64 1, i64 5, i64 0)", start)
    code = ir[start:ir.index("  %fringe =", start)].splitlines()
    if mode == "panel8":
        # Four 37-row and three 36-row blocks own each 256-row panel.
        code = [
            "  %panel = udiv i64 %bid, 7",
            "  %slot = urem i64 %bid, 7",
            "  %wide = icmp ult i64 %slot, 4",
            "  %extra = select i1 %wide, i64 %slot, i64 4",
            "  %shift = shl i64 %panel, 8",
            "  %mul = mul i64 %slot, 36",
            "  %within = add i64 %mul, %extra",
            "  %start = add i64 %shift, %within",
        ]

    def cfg(n):
        return (4 << 60) | (1 << 58) | (n << 25) | 16

    def stride(n):
        return (n << 40) | n

    code += [
        "  %base = shl i64 %start, 13",
        "  %write = shl i64 %start, 1",
        "  %fringe = select i1 %wide, i64 7, i64 6",
        f"  %cfg = select i1 %wide, i64 {cfg(57344)}, i64 {cfg(49152)}",
        f"  %stride = select i1 %wide, i64 {stride(57344)}, i64 {stride(49152)}",
        *ir[ir.index("  %outcfg =", start):ir.index("  %offset0 =", start)].splitlines(),
    ]
    # (GM row, UB row, active row count). UB [0, 240 KiB) stores inputs,
    # with results immediately after it. Reuse only the first seven rows.
    layout = [(0, 0, 7), (7, 7, 8), (15, 15, 8), (30, 23, "%fringe"),
              (23, 0, 4), (27, 4, 2), (29, 6, 1)]

    def issue(i):
        src, buf, rows = layout[i]
        c, s = ("%cfg", "%stride") if rows == "%fringe" else (cfg(rows*8192), stride(rows*8192))
        code.extend([
            f"  %offset{i} = add i64 %base, {src*8192}",
            f"  %gm{i} = getelementptr i8, ptr addrspace(1) %0, i64 %offset{i}",
            f"  %ub{i} = inttoptr i64 {buf*8192} to ptr addrspace(6)",
            f"  call void @llvm.hivm.MOV.OUT.TO.UB.ALIGN.V2.f16.DV(ptr addrspace(6) %ub{i}, ptr addrspace(1) %gm{i}, i64 {c}, i64 {s})",
            f"  call void @llvm.hivm.SET.FLAG.IMM(i64 4, i64 1, i64 {i})",
        ])

    for i in range(4):
        issue(i)
    for i, (src, _, rows) in enumerate(layout):
        code += [
            f"  call void @llvm.hivm.WAIT.FLAG.IMM(i64 4, i64 1, i64 {i})",
            f"  %dest{i} = inttoptr i64 {245760+src*2} to ptr addrspace(6)",
            f"  call ptc_simdvf void @ot_hidden(ptr addrspace(6) %ub{i}, ptr addrspace(6) %dest{i}, i64 {rows})",
        ]
        if i == 0:
            code += ["  call void @llvm.hivm.SET.FLAG.IMM(i64 1, i64 4, i64 0)",
                     "  call void @llvm.hivm.WAIT.FLAG.IMM(i64 1, i64 4, i64 0)"]
            for j in range(4, 7):
                issue(j)
    tail = ir[end:].replace("%results = inttoptr i64 196608", "%results = inttoptr i64 245760")
    return ir[:start] + "\n".join(code) + "\n" + tail
