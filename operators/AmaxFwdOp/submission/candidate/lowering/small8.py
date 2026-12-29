"""Single16: one aligned output burst per 4 BF16 rows or 8 FP16 rows."""
from hashlib import sha256

import dma


def transform(ir, bf):
    expected = ("744aaec57dfd790b5cbe92830ab1ef8ab721c286d3cff924366c4c10ef6b3f57"
                if bf else "daa4cd3838df7eca0adca89cf1707b4e68782565b54a3ce3c4518ada59e28f20")
    if sha256(ir.encode()).hexdigest() != expected:
        raise ValueError("single16 requires the R6 divide lowering")
    ub, gm = "ptr addrspace(6)", "ptr addrspace(1)"
    prefix = ir[:ir.index("  %active =")]
    if not bf:
        # Eight partial vectors per plane, above the final output at 192 KiB.
        for i in range(3):
            prefix = prefix.replace(f"inttoptr i64 {163840+i*1280} to",
                                    f"inttoptr i64 {197120+i*2048} to")
        start = prefix.index("define internal ptc_simdvf void @ot_merge(")
        merge = prefix[start:].replace("i64 %count) #0", "i64 %count, i64 %begin) #0")
        prefix = prefix[:start] + merge.replace("[ 0, %entry ]", "[ %begin, %entry ]")

    # One block reads 256 KiB. Stage three 64 KiB slots and recycle slot 0
    # only after its first vector consumer signals the read pipeline.
    width = 8 if bf else 16
    head = 49152 if bf else 57344
    stride = 65536 if bf else 1048576
    lines = ["  %active = icmp ult i64 %bid, 16",
             "  br i1 %active, label %allocate, label %done", "allocate:",
             f"  %base = shl i64 %bid, {18 if bf else 16}",
             f"  %write = mul i64 %bid, {width}",
             f"  %outcfg = add i64 0, {(1<<58)|(width<<25)|16}",
             f"  %outstride = add i64 0, {(width<<40)|width}"]

    def issue(i, source, dest, size):
        lines.extend([f"  %at{i} = add i64 %base, {source}",
                      f"  %gm{i} = getelementptr i8, {gm} %0, i64 %at{i}",
                      f"  %ub{i} = inttoptr i64 {dest} to {ub}",
                      f"  call void @llvm.hivm.MOV.OUT.TO.UB.ALIGN.V2.f16.DV({ub} %ub{i}, {gm} %gm{i}, i64 {(1<<58)|(size<<25)|16}, i64 {(size<<40)|size})",
                      f"  call void @llvm.hivm.SET.FLAG.IMM(i64 4, i64 1, i64 {i%4})"])

    for i in range(3):
        issue(i, i*stride, i*65536, 65536)
    for i in range(5):
        lines.append(f"  call void @llvm.hivm.WAIT.FLAG.IMM(i64 4, i64 1, i64 {i%4})")
        if bf:
            name = ("row","row","row","part","last")[i]
            dst = (196608,196610,196612,197120,196614)[i]
            src, args = i, ""
        elif i < 3:
            name, dst, src, args = "part", 197120+i*2048, i, ", i64 8"
        else:
            # Merge [0,7) then [7,8), indexing the same partial vectors.
            name, dst, src = "merge", 196608, 3
            args = ", i64 7, i64 0" if i==3 else ", i64 8, i64 7"
        lines.extend([f"  %dest{i} = inttoptr i64 {dst} to {ub}",
                      f"  call ptc_simdvf void @ot_{name}({ub} %ub{src}, {ub} %dest{i}{args})"])
        if i == 0:
            lines.extend(["  call void @llvm.hivm.SET.FLAG.IMM(i64 1, i64 4, i64 0)",
                          "  call void @llvm.hivm.WAIT.FLAG.IMM(i64 1, i64 4, i64 0)"])
            issue(3, 3*stride, 0, head)
            issue(4, 3*stride+head, head, 65536-head)
    suffix = ir[ir.index("  call void @llvm.hivm.SET.FLAG.IMM(i64 1, i64 5,"):]
    out = prefix + "\n".join(lines) + "\n" + suffix
    if bf:
        out, changed = dma.transform(out, "stripe")
        assert changed == 5
    return dma.bypass(out)
