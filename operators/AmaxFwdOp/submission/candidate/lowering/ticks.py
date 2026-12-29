"""Non-scoring scalar timestamps for the two short R5 taillane kernels.

Pass a 512-byte aligned GM output backed by at least 32 * 512 bytes, not
an ordinary Amax output. The first six int64 words of each active block
record start, issued, drained, empty barrier, adjacent read and block+1.
"""
from hashlib import sha256


def transform(ir):
    if sha256(ir.encode()).hexdigest() not in {
        "868cea394c584e95afe5a061b4338bb27eba0e512deb1ce74f59a28796f6a0da",
        "f94ca920b9575c9b3075dfba6d4d87c19a52b24c77e08e5d964feab233e693d2",
    }:
        raise ValueError("expected the pinned R5 taillane BF16 or FP16 LLVM module")
    first = ir.index("  call void @llvm.hivm.MOV.OUT.TO.UB.")
    writeback = ir.index("  call void @llvm.hivm.SET.FLAG.IMM(i64 1, i64 5, i64 0)")
    done = ir.index("  br label %done", writeback)
    end = ir.index("\n}", done)+2
    clock = "call i64 @llvm.hivm.GET.SYS.CNT()"
    drain = "  call void @llvm.hivm.BARRIER(i64 6)"
    # Keep all sampled values in scalar SSA until the last clock read.
    lines = [ir[:first] + "  %tick0 = " + clock, ir[first:writeback].rstrip(),
             "  %tick1 = " + clock, drain, "  %tick2 = " + clock,
             drain, "  %tick3 = " + clock, "  %tick4 = " + clock,
             "  %tick5 = add i64 %bid, 1",
             "  %slot = shl i64 %bid, 9",
             "  %trace = getelementptr i8, ptr addrspace(1) %1, i64 %slot"]
    for i in range(6):
        lines += [f"  %dst{i} = getelementptr i64, ptr addrspace(1) %trace, i64 {i}",
                  f"  store volatile i64 %tick{i}, ptr addrspace(1) %dst{i}, align 8"]
    lines += [drain, ir[done:end], "declare i64 @llvm.hivm.GET.SYS.CNT()"]
    return "\n".join(lines) + ir[end:]


def trace(ir, offset):
    """Clock the full path. Keep slot 0 and 1 for a contiguous Amax result."""
    clock="call i64 @llvm.hivm.GET.SYS.CNT()"
    bar="  call void @llvm.hivm.BARRIER(i64 6)"
    start=ir.index("  %6 = call i64 @llvm.hivm.GET.CTRL()")
    dma=ir.index("  call void @llvm.hivm.MOV.OUT.TO.UB.")
    end=ir.index(bar,dma)
    lines=[ir[:start]+"  %t0 = "+clock, ir[start:dma]+"  %t1 = "+clock,
           ir[dma:end]+"  %t2 = "+clock,bar,"  %t3 = "+clock,bar,"  %t4 = "+clock,
           "  %t5 = add i64 %bid, 1","  %trace_slot = shl i64 %bid, 9",
           f"  %record = add i64 %trace_slot, {1024-offset}",
           "  %trace = getelementptr i8, ptr addrspace(1) %1, i64 %record"]
    for i in range(6):
        lines.extend([f"  %dst{i} = getelementptr i64, ptr addrspace(1) %trace, i64 {i}",
                      f"  store volatile i64 %t{i}, ptr addrspace(1) %dst{i}, align 8"])
    return "\n".join(lines+[ir[end:],"declare i64 @llvm.hivm.GET.SYS.CNT()",""])
