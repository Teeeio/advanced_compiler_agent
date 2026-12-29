"""OpenTileAS 9579 Amax 2048x11008 FP32. Two rows per DMA, no overlapping tail."""
from hashlib import sha256

GRAPH = "02734b0f187c26c1a2c871ee6f5adb8e0cd4af2380ad48783b46874d6097298b"
UB, GM = "ptr addrspace(6)", "ptr addrspace(1)"
V, P = "<64 x float>", "<256 x i1>"
ROW = 11008 * 4


def transform(ll, graph):
    if sha256(graph).hexdigest() != GRAPH:
        return ll, 0
    head = ll.index("define internal ptc_simdvf")
    entry = ll.index("define dso_local ptc_kernel void @_amax(")
    end = ll.index("\n}", entry) + 2
    prefix = ll[entry:ll.index("  br i1 %11,", entry)]
    assert "%11 = icmp eq i64 %10, 0" in prefix and "GET.SUBBLOCKID" in prefix
    assert ll.count("ptc_kernel void ") == 1 and 'target-cpu"="dav-c310-vec"' in ll
    code = [f"define internal ptc_simdvf void @ot_mlp({UB} %src, {UB} %dst, i64 %count) #0 {{",
            "entry:",
            f"  %mask = call {P} @llvm.hivm.pset.b32(i32 0)",
            f"  %one = call {P} @llvm.hivm.pset.b32(i32 2)",
            "  br label %row", "row:",
            "  %r = phi i64 [ 0, %entry ], [ %nr, %finish ]",
            f"  %off = mul i64 %r, {ROW}",
            f"  %base = getelementptr i8, {UB} %src, i64 %off"]

    def load(name, base):
        for j in range(4):
            code.append(f"  %{name}p{j} = getelementptr i8, {UB} %{base}, i64 {j*256}")
            code.append(f"  %{name}{j} = call {V} @llvm.hivm.vldsx1.v64f32({UB} %{name}p{j}, i32 0, i32 0, i32 0)")

    def vmax(name, a, b):
        code.append(f"  %{name} = call {V} @llvm.hivm.vmax.s.x.v64f32({V} %{a}, {V} %{b}, {P} %mask)")

    # 43 groups of four full vectors. The first group initializes all chains.
    load("first", "base")
    code += ["  br label %loop", "loop:",
             "  %pos = phi i64 [ 1024, %row ], [ %next, %loop ]"]
    for j in range(4):
        code.append(f"  %acc{j} = phi {V} [ %first{j}, %row ], [ %v{j}, %loop ]")
    code.append(f"  %tile = getelementptr i8, {UB} %base, i64 %pos")
    load("x", "tile")
    for j in range(4):
        vmax(f"v{j}", f"acc{j}", f"x{j}")
    code += ["  %next = add i64 %pos, 1024", f"  %more = icmp ult i64 %next, {ROW}",
             "  br i1 %more, label %loop, label %finish", "finish:"]
    vmax("lo", "v0", "v2")
    vmax("hi", "v1", "v3")
    vmax("peak", "lo", "hi")
    code += [f"  %value = call {V} @llvm.hivm.vcmax.s.x.v64f32({V} %peak, {P} %mask)",
             f"  %out = getelementptr float, {UB} %dst, i64 %r",
             f"  call void @llvm.hivm.vstsx1.v64f32({V} %value, {UB} %out, i32 0, i32 5, i32 0, {P} %one)",
             "  %nr = add i64 %r, 1", "  %again = icmp ult i64 %nr, %count",
             "  br i1 %again, label %row, label %exit", "exit:", "  ret void", "}", "",
             prefix.rstrip(), "  br i1 %11, label %issue, label %done", "issue:",
             "  %bid = call i64 @llvm.hivm.GET.BLOCK.IDX()",
             "  %wide = icmp ult i64 %bid, 32",
             "  %extra = select i1 %wide, i64 %bid, i64 32",
             "  %mul = mul i64 %bid, 36", "  %start = add i64 %mul, %extra",
             f"  %base = getelementptr float, {GM} %0, i64 0",
             f"  %origin = mul i64 %start, {ROW}",
             f"  %src = getelementptr i8, {GM} %base, i64 %origin",
             f"  %ub0 = inttoptr i64 0 to {UB}", f"  %ub1 = inttoptr i64 {2*ROW} to {UB}",
             f"  %dst = inttoptr i64 {4*ROW} to {UB}"]

    def cfg(n):
        return (1 << 58) | (n << 25) | 16

    def stride(n):
        return (n << 40) | n

    def flag(op, src, dst, slot):
        code.append(f"  call void @llvm.hivm.{op}.FLAG.IMM(i64 {src}, i64 {dst}, i64 {slot})")

    def issue(i, n):
        s = i % 2
        if i >= 2:
            flag("WAIT", 1, 4, s)
        code.append(f"  %gm{i} = getelementptr i8, {GM} %src, i64 {2*i*ROW}")
        code.append(f"  call void @llvm.hivm.MOV.OUT.TO.UB.ALIGN.V2.f32.DV({UB} %ub{s}, {GM} %gm{i}, i64 {cfg(n*ROW)}, i64 {stride(n*ROW)})")
        flag("SET", 4, 1, s)

    def consume(i, n):
        s = i % 2
        flag("WAIT", 4, 1, s)
        code.append(f"  %out{i} = getelementptr float, {UB} %dst, i64 {2*i}")
        code.append(f"  call ptc_simdvf void @ot_mlp({UB} %ub{s}, {UB} %out{i}, i64 {n})")

    issue(0, 2)
    issue(1, 2)
    for i in range(18):
        consume(i, 2)
        if i < 16:
            flag("SET", 1, 4, i % 2)
            issue(i + 2, 2)
    code += ["  br i1 %wide, label %tail, label %store", "tail:"]
    flag("SET", 1, 4, 0)
    issue(18, 1)
    consume(18, 1)
    code += ["  br label %store", "store:"]
    flag("SET", 1, 5, 0)
    flag("WAIT", 1, 5, 0)
    code += [f"  %output = getelementptr float, {GM} %1, i64 %start",
             f"  %cfg = select i1 %wide, i64 {cfg(148)}, i64 {cfg(144)}",
             f"  %stride = select i1 %wide, i64 {stride(148)}, i64 {stride(144)}",
             f"  call void @llvm.hivm.MOV.UB.TO.OUT.ALIGN.V2.DV({GM} %output, {UB} %dst, i64 %cfg, i64 %stride)",
             "  call void @llvm.hivm.BARRIER(i64 6)", "  br label %done", "done:", "  ret void", "}"]
    return ll[:head] + "\n".join(code) + ll[end:], 1
