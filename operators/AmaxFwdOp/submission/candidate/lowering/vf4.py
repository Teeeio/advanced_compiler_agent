"""Four independent max chains for OpenTileAS 999069b7's plain Amax row VF.

Only the exact dense UB load, full-mask FP16/FP32 vmax, vcmax, point-store
recipe is accepted. No tail, producer expression, conversion or extra use.
The tree reorders comparisons, retaining the original HiVM NaN propagation
operations. NaN payloads and the sign of equal zeroes are not tie-breakers.
"""
import re

_VF = re.compile(r"^define internal ptc_simdvf void @_amax(?:_partial)?_vf_\d+\([^\n]+\{\n(.*?)^\}", re.M | re.S)


def transform(ll: str) -> tuple[str, int]:
    changed = 0

    def rewrite(m):
        nonlocal changed
        body = m[1]
        shape = re.search(r"%17 = icmp slt i64 %16, (\d+)\n.*?%20 = mul i32 %19, (\d+)\n", body, re.S)
        if not shape:
            return m[0]
        rows, cols = map(int, shape.groups())
        half = "pset.b16(i32 0)" in body
        vec, suffix, size, mode = ("<128 x half>", "v128f16", 2, 4) if half else ("<64 x float>", "v64f32", 4, 5)
        lanes = 256 // size
        chunks, tail = divmod(cols, lanes)
        if tail or chunks < 8 or chunks % 4 or rows * cols * size > 2**31 - 1:
            return m[0]
        load = f"call {vec} @llvm.hivm.vldsx1.{suffix}(ptr addrspace(6) {{p}}, i32 0, i32 0, i32 0)"
        vmax = f"call {vec} @llvm.hivm.vmax.s.x.{suffix}({vec} {{a}}, {vec} {{b}}, <256 x i1> %13)"
        expected = f"""  %13 = call <256 x i1> @llvm.hivm.pset.b{size*8}(i32 0)
  %14 = call <256 x i1> @llvm.hivm.pset.b{size*8}(i32 2)
  br label %15

15:
  %16 = phi i64 [ %50, %43 ], [ 0, %12 ]
  %17 = icmp slt i64 %16, {rows}
  br i1 %17, label %18, label %51

18:
  %19 = trunc i64 %16 to i32
  %20 = mul i32 %19, {cols}
  %21 = mul i32 %19, {cols*size}
  %22 = ptrtoint ptr addrspace(6) %1 to i64
  %23 = inttoptr i64 %22 to ptr addrspace(6)
  %24 = sext i32 %21 to i64
  %25 = getelementptr i8, ptr addrspace(6) %23, i64 %24
  %26 = {load.format(p='%25')}
  br label %27

27:
  %28 = phi i64 [ %42, %31 ], [ 1, %18 ]
  %29 = phi {vec} [ %41, %31 ], [ %26, %18 ]
  %30 = icmp slt i64 %28, {chunks}
  br i1 %30, label %31, label %43

31:
  %32 = trunc i64 %28 to i32
  %33 = mul i32 %32, {lanes}
  %34 = add i32 %20, %33
  %35 = mul i32 %34, {size}
  %36 = ptrtoint ptr addrspace(6) %1 to i64
  %37 = inttoptr i64 %36 to ptr addrspace(6)
  %38 = sext i32 %35 to i64
  %39 = getelementptr i8, ptr addrspace(6) %37, i64 %38
  %40 = {load.format(p='%39')}
  %41 = {vmax.format(a='%29', b='%40')}
  %42 = add i64 %28, 1
  br label %27

43:
  %44 = call {vec} @llvm.hivm.vcmax.s.x.{suffix}({vec} %29, <256 x i1> %13)
  %45 = mul i32 %19, {size}
  %46 = ptrtoint ptr addrspace(6) %8 to i64
  %47 = inttoptr i64 %46 to ptr addrspace(6)
  %48 = sext i32 %45 to i64
  %49 = getelementptr i8, ptr addrspace(6) %47, i64 %48
  call void @llvm.hivm.vstsx1.{suffix}({vec} %44, ptr addrspace(6) %49, i32 0, i32 {mode}, i32 0, <256 x i1> %14)
  %50 = add i64 %16, 1
  br label %15

51:
  ret void
"""
        if re.sub(r" +; preds = [^\n]*", "", body) != expected:
            return m[0]

        def extra_loads(base, tag):
            code = ""
            for i in (1, 2, 3):
                ptr = f"%vf4.{tag}.ptr{i}"
                code += f"  {ptr} = getelementptr i8, ptr addrspace(6) {base}, i64 {i*256}\n"
                code += f"  %vf4.{tag}{i} = {load.format(p=ptr)}\n"
            return code

        phis = updates = ""
        for i in (1, 2, 3):
            phis += f"  %vf4.acc{i} = phi {vec} [ %vf4.next{i}, %31 ], [ %vf4.seed{i}, %18 ]\n"
            updates += f"  %vf4.next{i} = " + vmax.format(a=f"%vf4.acc{i}", b=f"%vf4.in{i}") + "\n"
        merge = ("  %vf4.lo = " + vmax.format(a="%29", b="%vf4.acc1") + "\n"
                 "  %vf4.hi = " + vmax.format(a="%vf4.acc2", b="%vf4.acc3") + "\n"
                 "  %vf4.best = " + vmax.format(a="%vf4.lo", b="%vf4.hi") + "\n")
        new = body.replace("  br label %27", extra_loads("%25", "seed") + "  br label %27", 1)
        new = new.replace("[ 1, %18 ]", "[ 4, %18 ]").replace("  %30 =", phis + "  %30 =")
        new = new.replace("  %41 =", extra_loads("%39", "in") + "  %41 =")
        new = new.replace("  %42 = add i64 %28, 1", updates + "  %42 = add i64 %28, 4")
        new = new.replace(f"{vec} %29, <256 x i1>", f"{vec} %vf4.best, <256 x i1>")
        changed += 1
        return m[0].replace(body, new.replace("  %44 =", merge + "  %44 ="))

    return _VF.sub(rewrite, ll), changed
