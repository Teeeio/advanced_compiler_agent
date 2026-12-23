"""910B2C proposals for equal FP32 Add and BF16 row reductions, 4096 columns."""
if __package__ and "." in __package__:
    from ..ac import open_y
    from ..bc import proposals
else:
    from ac import open_y
    from bc import proposals


MENU = {
    "add": {
        "pair8k": "每片连续搬运两行，交错处理两片。复用输入缓冲区存放和，减少搬运次数。",
        "stream8": "每个子核连续处理八行，交错执行读入、加法与回写，减少核块调度。",
    },
    "rms": {
        "prefetch512": "沿用 512 列归约和整行回写，交替预取下一片输入，尝试隐藏读取延时。",
        "pipe512": "保留 512 列计算顺序，仅在相邻向量运算之间使用向量屏障，减少全管线等待。",
    },
    "amax": {
        "prefetchMax": "沿用交替预取，将每片扩大到 512 列，减少每行读取次数。",
        "maxUnroll": "按 1024 列展开四片，消除循环中的行列索引计算，保留 FP32 最大值归约。",
    },
}


def transform(op, name, source):
    if name not in MENU[op]:
        raise ValueError((op, name))
    if op == "add":
        begin = source.index("            with T.Kernel(")
        end = source.index("\n\n        return main", begin)
        # 4 x 8192 FP32 elements (128 KiB) or 6 x 4096 (96 KiB).
        if name == "pair8k":
            body = '''            with T.Kernel(m // 8, is_npu=True) as (pid, vid):
                r = (pid * 2 + vid) * 4
                x = T.alloc_ub((2, width), kind)
                y = T.alloc_ub((2, width), kind)
                x1 = T.alloc_ub((2, width), kind)
                y1 = T.alloc_ub((2, width), kind)
                with T.Scope("V"):
                    T.copy(A[r, 0], x)
                    T.copy(B[r, 0], y)
                    T.barrier_all()
                    T.copy(A[r + 2, 0], x1)
                    T.copy(B[r + 2, 0], y1)
                    T.tile.add(x, x, y)
                    T.barrier_all()
                    T.copy(x, C[r, 0])
                    T.tile.add(x1, x1, y1)
                    T.barrier_all()
                    T.copy(x1, C[r + 2, 0])'''
        else:
            body = '''            with T.Kernel(m // 16, is_npu=True) as (pid, vid):
                r = (pid * 2 + vid) * 8
                x0 = T.alloc_ub((1, width), kind)
                y0 = T.alloc_ub((1, width), kind)
                z0 = T.alloc_ub((1, width), kind)
                x1 = T.alloc_ub((1, width), kind)
                y1 = T.alloc_ub((1, width), kind)
                z1 = T.alloc_ub((1, width), kind)
                with T.Scope("V"):
                    T.copy(A[r, 0], x0)
                    T.copy(B[r, 0], y0)
                    T.barrier_all()'''
            for i in range(8):
                slot, other = i % 2, 1 - i % 2
                if i < 7:
                    body += f'''
                    T.copy(A[r + {i+1}, 0], x{other})
                    T.copy(B[r + {i+1}, 0], y{other})'''
                body += f'''
                    T.tile.add(z{slot}, x{slot}, y{slot})'''
                if i:
                    body += f'''
                    T.copy(z{other}, C[r + {i-1}, 0])'''
                body += "\n                    T.barrier_all()"
            body += "\n                    T.copy(z1, C[r + 7, 0])"
        return source[:begin] + body + source[end:]

    if op == "rms":
        code = proposals.transform(op, source)
        if name == "pipe512":
            lines = code.splitlines(keepends=True)
            for i, line in enumerate(lines):
                if (line.strip() == "T.barrier_all()" and "T.tile." in lines[i-1]
                        and "T.tile." in lines[i+1]):
                    lines[i] = line.replace("T.barrier_all()", 'T.pipe_barrier("V")')
            return "".join(lines)
        code = code.replace("                xf = T.alloc_ub", """                x1 = T.alloc_ub((8, block), kind)
                xf = T.alloc_ub""")
        begin = code.index("                    T.tile.cast(xf, x,")
        end = code.index("                    T.reduce_sum(", begin)
        body = ""
        for i in range(8):
            cur, other = ("x1", "x") if i % 2 else ("x", "x1")
            if i < 7:
                body += f"                    T.copy(A[row, {i+1} * block], {other})\n"
            body += f'''                    T.tile.cast(xf, {cur}, "CAST_NONE", 8 * block)
                    T.pipe_barrier("V")
                    T.tile.mul({"square" if i else "acc"}, xf, xf)
'''
            if i:
                body += '''                    T.pipe_barrier("V")
                    T.tile.add(acc, acc, square)
'''
            body += "                    T.barrier_all()\n"
        return code[:begin] + body + code[end:]

    if name == "prefetchMax":
        return open_y.transform(op, source).replace("width = WIDTHS[variant]", "width = 512")
    code = proposals.transform(op, source)
    begin = code.index("                    for k in T.serial(groups")
    end = code.index("                    T.reduce_max(", begin)
    body = "".join(f'''                    T.copy(A[r, {j} * block], raw)
                    T.barrier_all()
                    T.tile.cast(tile, raw, "CAST_NONE", 16 * block)
                    T.pipe_barrier("V")
                    T.tile.max(acc, acc, tile)
                    T.barrier_all()
''' for j in range(1, 4))
    return code[:begin] + body + code[end:]
