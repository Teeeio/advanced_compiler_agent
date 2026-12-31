"""Rebuild R35 base from local pipe8 LLVM output, then check every object."""

from hashlib import sha256
from pathlib import Path
import argparse
import json
import os
import subprocess

HERE = Path(__file__).resolve().parent
CASES = json.loads((HERE / "identity.json").read_bytes())
ub, gm = "ptr addrspace(6)", "ptr addrspace(1)"


def fp16_prefix(old):
    # R21 folds the four planes into one vector loop. R25 splits off the last plane.
    vf = old[: old.index("  %write = ", old.index("  %peak ="))]
    vf = vf.replace("@ot_part(", "@ot_row(").replace(", i64 %count) #0", ") #0")
    vf = vf[: vf.index("  br label %row")] + vf[vf.index("  %first0Ptr =") :]
    vf = (
        vf.replace("%base,", "%src,").replace("%row ]", "%entry ]").replace("%next, 8192", "%next, 32768")
    )
    vf += """  %value = call <128 x half> @llvm.hivm.vcmax.s.x.v128f16(<128 x half> %peak, <256 x i1> %mask)
  call void @llvm.hivm.vstsx1.v128f16(<128 x half> %value, ptr addrspace(6) %dst, i32 0, i32 4, i32 0, <256 x i1> %one)
  ret void
}

"""
    header, vf = vf[: vf.index("define internal")], vf[vf.index("define internal") :]
    part = (
        vf[: vf.index("  %value =")]
        .replace("@ot_row(", "@part25(")
        .replace("%next, 32768", "%next, 24576")
    )
    part += f"""  call void @llvm.hivm.vstsx1.v128f16(<128 x half> %peak, {ub} %dst, i32 0, i32 1, i32 0, <256 x i1> %mask)
  ret void
}}

"""
    last = vf.replace("@ot_row(", "@last25(").replace("%next, 32768", "%next, 8192")
    last = last.replace(
        "  %value = call",
        f"""  %carry = inttoptr i64 163840 to {ub}
  %prev = call <128 x half> @llvm.hivm.vldsx1.v128f16({ub} %carry, i32 0, i32 0, i32 0)
  %joint = call <128 x half> @llvm.hivm.vmax.s.x.v128f16(<128 x half> %prev, <128 x half> %peak, <256 x i1> %mask)
  %value = call""",
    ).replace("vcmax.s.x.v128f16(<128 x half> %peak", "vcmax.s.x.v128f16(<128 x half> %joint")
    return header + vf + part + last


def relay(pipe):
    # Two BF16 rows per block. Issue all three reads before waiting for row 0.
    code = pipe[: pipe.index("  %active =")].replace("inttoptr i64 197120 ", "inttoptr i64 198656 ")
    code += f"""  %base = shl i64 %bid, 17
  %write = shl i64 %bid, 10
  %outcfg = add i64 0, {(1<<58)|(2<<25)|32}
  %outstride = add i64 0, {(512<<40)|512}
"""
    for i, (pos, size) in enumerate(((0, 65536), (65536, 49152), (114688, 16384))):
        cfg = (4 << 60) | (1 << 58) | (size << 25) | 16
        code += f"""  %at{i} = add i64 %base, {pos}
  %gm{i} = getelementptr i8, {gm} %0, i64 %at{i}
  %ub{i} = inttoptr i64 {pos} to {ub}
  call void @llvm.hivm.MOV.OUT.TO.UB.ALIGN.V2.f16.DV({ub} %ub{i}, {gm} %gm{i}, i64 {cfg}, i64 {(size<<40)|size})
  call void @llvm.hivm.SET.FLAG.IMM(i64 4, i64 1, i64 {i})
"""
    for i, (op, dst) in enumerate((("row", 196608), ("part", 198656), ("last", 197120))):
        code += f"""  call void @llvm.hivm.WAIT.FLAG.IMM(i64 4, i64 1, i64 {i})
  %dst{i} = inttoptr i64 {dst} to {ub}
  call ptc_simdvf void @ot_{op}({ub} %ub{i}, {ub} %dst{i})
"""
        if op == "part":
            continue
        name, base, off = ("first", "%1", "%write") if i == 0 else ("second", "%first", "512")
        code += f"""  call void @llvm.hivm.SET.FLAG.IMM(i64 1, i64 5, i64 {i//2})
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 1, i64 5, i64 {i//2})
  %{name} = getelementptr i8, {gm} {base}, i64 {off}
  call void @llvm.hivm.MOV.UB.TO.OUT.ALIGN.V2.DV({gm} %{name}, {ub} %dst{i}, i64 {(1<<58)|(2<<25)|16}, i64 %outstride)
"""
    return code + pipe[pipe.index("  call void @llvm.hivm.BARRIER(i64 6)") :]


def tail(pipe):
    # All 56 blocks handle b and b+56. Only 16 also handle b+112 in two pieces.
    kernel = pipe[pipe.index("define dso_local") : pipe.index("  %slot =")].replace(
        "%bid, 26", "%bid, 56"
    )
    drain = pipe[pipe.index("  call void @llvm.hivm.BARRIER(i64 6)") :]
    kernel += """  %base = shl i64 %bid, 13
  %write = shl i64 %bid, 9
  %extra = icmp ult i64 %bid, 16
"""
    step = (8192 << 40) | (1 << 20)
    outcfg = (1 << 58) | (2 << 25) | 16
    outstep = (512 << 40) | 512
    for i in range(3):
        if i == 2:
            kernel += "  br i1 %extra, label %third, label %consume\nthird:\n"
        cfg = (4 << 60) | (1 << 58) | (8192 << 25) | ((3 if i == 2 else 4) << 4)
        kernel += f"""  %off{i} = add i64 %base, {i*56*8192}
  %gm{i} = getelementptr i8, {gm} %0, i64 %off{i}
  %buf{i} = inttoptr i64 {i*32768} to {ub}
  call void @llvm.hivm.MOV.OUT.TO.UB.ALIGN.V2.f16.DV({ub} %buf{i}, {gm} %gm{i}, i64 {cfg}, i64 {step})
  call void @llvm.hivm.SET.FLAG.IMM(i64 4, i64 1, i64 {i})
"""
    kernel += f"""  %plane = getelementptr i8, {gm} %gm2, i64 3145728
  %tail = inttoptr i64 90112 to {ub}
  call void @llvm.hivm.MOV.OUT.TO.UB.ALIGN.V2.f16.DV({ub} %tail, {gm} %plane, i64 {(4<<60)|(1<<58)|(8192<<25)|16}, i64 {(8192<<40)|8192})
  call void @llvm.hivm.SET.FLAG.IMM(i64 4, i64 1, i64 3)
"""
    kernel += "  br label %consume\nconsume:\n"
    for i in range(3):
        if i == 2:
            kernel += "  br i1 %extra, label %finish3, label %drain\nfinish3:\n"
        kernel += f"""  call void @llvm.hivm.WAIT.FLAG.IMM(i64 4, i64 1, i64 {i})
  %src{i} = inttoptr i64 {i*32768} to {ub}
  %dst{i} = inttoptr i64 {131072+i*512} to {ub}
"""
        if i < 2:
            kernel += f"  call ptc_simdvf void @ot_row({ub} %src{i}, {ub} %dst{i})\n"
        else:
            kernel += f"""  %carry = inttoptr i64 163840 to {ub}
  call ptc_simdvf void @part25({ub} %src2, {ub} %carry)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 4, i64 1, i64 3)
  %final = inttoptr i64 90112 to {ub}
  call ptc_simdvf void @last25({ub} %final, {ub} %dst2)
"""
        kernel += f"""  call void @llvm.hivm.SET.FLAG.IMM(i64 1, i64 5, i64 {i})
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 1, i64 5, i64 {i})
  %skip{i} = add i64 %write, {i*56*512}
  %out{i} = getelementptr i8, {gm} %1, i64 %skip{i}
  call void @llvm.hivm.MOV.UB.TO.OUT.ALIGN.V2.DV({gm} %out{i}, {ub} %dst{i}, i64 {outcfg}, i64 {outstep})
"""
    kernel += "  br label %drain\ndrain:\n" + drain
    return fp16_prefix(pipe) + kernel


def mflow(pipe):
    # R14 hidden FP16. Send the first seven rows and the 4/5-row fringe early.
    lines = [
        "  %body = add i64 %start, 0",
        "  %tailbase = add i64 %start, 32",
        "  %rem = add i64 %tailbase, 0",
        "  %base = shl i64 %body, 13",
        "  %tail = shl i64 %rem, 13",
        "  %write = shl i64 %body, 1",
        "  %fringe = select i1 %wide, i64 5, i64 4",
    ]

    def desc(key, size, read=False):
        widths = (size,) if size else ((40960, 32768) if read else (10, 8))
        for field in ("cfg", "stride"):
            values = [
                (
                    ((4 << 60) if read else 0) | (1 << 58) | (n << 25) | 16
                    if field == "cfg"
                    else (n << 40) | n
                )
                for n in widths
            ]
            rhs = (
                f"add i64 0, {values[0]}"
                if size
                else f"select i1 %wide, i64 {values[0]}, i64 {values[1]}"
            )
            lines.append(f"  %{key}{field} = {rhs}")

    # (row in 32-row body, UB input slot, count). Keep fringe results
    # in a separate 64-byte sector to permit early V -> MTE3 signalling.
    layout = [
        (0, 0, 7),
        (32, 7, 0),
        (7, 12, 8),
        (15, 20, 8),
        (23, 28, 2),
        (25, 0, 4),
        (29, 4, 2),
        (31, 6, 1),
    ]

    def issue(i):
        row, slot, count = layout[i]
        addr = "%tail" if not count else f"%offset{i}"
        if count:
            lines.append(f"  %offset{i} = add i64 %base, {row*8192}")
        desc(f"in{i}", count * 8192, True)
        lines.extend(
            [
                f"  %gm{i} = getelementptr i8, {gm} %0, i64 {addr}",
                f"  %ub{i} = inttoptr i64 {slot*8192} to {ub}",
                f"  call void @llvm.hivm.MOV.OUT.TO.UB.ALIGN.V2.f16.DV({ub} %ub{i}, {gm} %gm{i}, i64 %in{i}cfg, i64 %in{i}stride)",
                f"  call void @llvm.hivm.SET.FLAG.IMM(i64 4, i64 1, i64 {i})",
            ]
        )

    for i in range(5):
        issue(i)
    for i, (row, _, count) in enumerate(layout):
        lines.extend(
            [
                f"  call void @llvm.hivm.WAIT.FLAG.IMM(i64 4, i64 1, i64 {i})",
                f"  %dest{i} = inttoptr i64 {245760 + 2*row} to {ub}",
                f"  call ptc_simdvf void @ot_hidden({ub} %ub{i}, {ub} %dest{i}, i64 {count or '%fringe'})",
            ]
        )
        if i == 0:
            lines.extend(
                [
                    "  call void @llvm.hivm.SET.FLAG.IMM(i64 1, i64 4, i64 0)",
                    "  call void @llvm.hivm.WAIT.FLAG.IMM(i64 1, i64 4, i64 0)",
                ]
            )
            for j in range(5, 8):
                issue(j)
    lines.extend(pipe[pipe.index("  %outcfg =") : pipe.index("  %offset0 =")].splitlines())
    end = pipe.index("  call void @llvm.hivm.SET.FLAG.IMM(i64 1, i64 5, i64 0)")
    return pipe[: pipe.index("  %base = shl i64 %start")] + "\n".join(lines) + "\n" + pipe[end:]


def checked(data, expected):
    actual = sha256(data).hexdigest()
    if actual != expected:
        raise ValueError(f"SHA-256 {actual}, expected {expected}")
    return data


def build(root, check_only):
    dest = root / "r35-base"
    if not check_only:
        dest.mkdir(exist_ok=True)
    for i, row in enumerate(CASES):
        cid = row["case_id"]
        original = (root / "ir" / row["graph"] / "after.ll").read_bytes()
        ir = checked(original, row["pipe8_ir"]).decode()
        if i < 2:
            ir = relay(ir) if i == 0 else tail(ir)
        elif i == 2:
            ir = mflow(ir)
        data = checked(ir.encode(), row["ir"])
        print(cid, "LLVM OK", row["ir"])
        obj = dest / (cid + ".npubin")
        if i >= 3:
            blob = (root / "precision" / cid / "amax.npubin").read_bytes()
            checked(blob, row["npubin"])
            if not check_only:
                obj.write_bytes(blob)
        elif not check_only:
            ll = dest / (cid + ".ll")
            ll.write_bytes(data)
            subprocess.run(
                [
                    os.environ["CCEC_REAL"],
                    "--cce-aicore-arch=dav-c310-vec",
                    "--cce-aicore-only",
                    "-O2",
                    "-cce-bitcode-is-aicore",
                    "-c",
                    str(ll),
                    "-o",
                    str(obj),
                ],
                check=True,
            )
            checked(obj.read_bytes(), row["npubin"])
    if not check_only:
        cann = Path(os.environ["ASCEND_HOME_PATH"])
        includes = [
            "include",
            "include/experiment",
            "include/experiment/runtime",
            "x86_64-linux/include",
            "x86_64-linux/pkg_inc",
            "pkg_inc",
        ]
        subprocess.run(
            [
                "g++",
                "-O2",
                "-shared",
                "-fPIC",
                "-std=c++17",
                *(f"-I{cann / s}" for s in includes),
                str(HERE / "mini12.cpp"),
                f"-L{cann}/lib64",
                f"-L{cann}/runtime/lib64",
                "-lruntime",
                "-lascendcl",
                "-o",
                str(dest / "mini12.so"),
            ],
            check=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pipe8", type=Path, nargs="?", default=Path.cwd())
    parser.add_argument("--check-only", action="store_true", help="verify IR without compiling")
    args = parser.parse_args()
    build(args.pipe8.resolve(), args.check_only)
