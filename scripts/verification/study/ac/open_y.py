NOTES = {
    "add": "读写搬运占比为 35.7% 和 23.2%，每个向量子核交替使用两套缓冲区处理四行，使相邻行的读取、加法和回写相互重叠。",
    "rms": "读写搬运占比为 33.8% 和 30.7%，保留归约顺序，仅把归一化回写段改为整行处理，减少小块传输和同步。",
    "amax": "读取占比为 51.6%，用两个输入缓冲区交替预取下一片，让读取与当前片的转换、取最大值重叠。",
    "minp": "耗时 154 微秒的归约在 64 行时只启动两个核块，每行切成 12 个完整段可把核块数提高到 24。",
    "topp": "读取和向量计算占比分别为 42.8% 和 41.9%，交替预取两个 128 列块并保持每路的顺序累加。",
    "ssd": "矩阵乘的 MAC 占比已达 87.7%，保留矩阵乘和衰减内核，利用 FP32 权重在乘法中提升输入精度，尝试省去显式转换的中间张量。",
}


def transform(op: str, source: str) -> str:
    if op == "add":
        return (source.replace("m * n // (width * 2)", "m * n // (width * 8)")
                .replace("r = (pid * 2 + vid) // (n // width)",
                         "r = ((pid * 2 + vid) // (n // width)) * 4")
                .replace('                with T.Scope("V"):', '''                x1 = T.alloc_ub((1, width), kind)
                y1 = T.alloc_ub((1, width), kind)
                z1 = T.alloc_ub((1, width), kind)
                with T.Scope("V"):''')
                .replace('''                    T.tile.add(z, x, y)
                    T.barrier_all()
                    T.copy(z, C[r, j])''', '''                    T.copy(A[r + 1, j], x1)
                    T.copy(B[(r + 1) * step, j], y1)
                    T.tile.add(z, x, y)
                    T.barrier_all()
                    T.copy(A[r + 2, j], x)
                    T.copy(B[(r + 2) * step, j], y)
                    T.tile.add(z1, x1, y1)
                    T.copy(z, C[r, j])
                    T.barrier_all()
                    T.copy(A[r + 3, j], x1)
                    T.copy(B[(r + 3) * step, j], y1)
                    T.tile.add(z, x, y)
                    T.copy(z1, C[r + 1, j])
                    T.barrier_all()
                    T.tile.add(z1, x1, y1)
                    T.copy(z, C[r + 2, j])
                    T.barrier_all()
                    T.copy(z1, C[r + 3, j])'''))

    if op == "rms":
        start = source.index("                    for k in T.serial(n // block):")
        end = source.index("\n\n        return main", start)
        return source.replace(source[start:end], '''                    T.copy(W[0, 0], w)
                    T.barrier_all()
                    T.tile.cast(wf, w, "CAST_NONE", n)
                    T.barrier_all()
                    for i in T.serial(8):
                        T.copy(A[row + i, 0], src)
                        T.barrier_all()
                        T.tile.cast(values, src, "CAST_NONE", n)
                        T.barrier_all()
                        T.tile.mul(scaled, values, inv[i])
                        T.barrier_all()
                        T.tile.mul(values, scaled, wf)
                        T.barrier_all()
                        T.tile.cast(dst, values, "CAST_RINT", n)
                        T.barrier_all()
                        T.copy(dst, C[row + i, 0])
                        T.barrier_all()''').replace("T.alloc_ub((1, block),", "T.alloc_ub((1, n),")

    if op == "amax":
        start = source.index("                    # 第一片初始化")
        end = source.index("                    T.reduce_max(acc, maxima", start)
        return source.replace(source[start:end], '''                    if kind == "float32":
                        T.copy(A[r, 0], acc)
                        T.barrier_all()
                        for k in T.serial(groups * (n // block) - 1):
                            row = r + ((k + 1) // (n // block)) * m
                            col = (k + 1) % (n // block) * block
                            T.copy(A[row, col], tile)
                            T.barrier_all()
                            T.tile.max(acc, acc, tile)
                            T.barrier_all()
                    else:
                        T.copy(A[r, 0], raw)
                        T.barrier_all()
                        T.copy(A[r, block], next_raw)
                        T.tile.cast(acc, raw, "CAST_NONE", 16 * block)
                        T.barrier_all()
                        for k in T.serial(groups * (n // block) // 2 - 1):
                            row0 = r + ((2 * k + 2) // (n // block)) * m
                            col0 = (2 * k + 2) % (n // block) * block
                            T.copy(A[row0, col0], raw)
                            T.tile.cast(tile, next_raw, "CAST_NONE", 16 * block)
                            T.pipe_barrier("V")
                            T.tile.max(acc, acc, tile)
                            T.barrier_all()
                            row1 = r + ((2 * k + 3) // (n // block)) * m
                            col1 = (2 * k + 3) % (n // block) * block
                            T.copy(A[row1, col1], next_raw)
                            T.tile.cast(tile, raw, "CAST_NONE", 16 * block)
                            T.pipe_barrier("V")
                            T.tile.max(acc, acc, tile)
                            T.barrier_all()
                        T.tile.cast(tile, next_raw, "CAST_NONE", 16 * block)
                        T.pipe_barrier("V")
                        T.tile.max(acc, acc, tile)
                        T.barrier_all()
''').replace('                raw = T.alloc_ub((16, block), kind)',
             '''                raw = T.alloc_ub((16, block), kind)
                next_raw = T.alloc_ub((16, block), kind)''')

    if op == "minp":
        return source.replace("parts = 1 if rows % 32 == 0 else 32",
                              "parts = 12 if rows % 32 == 0 and vocab % 96 == 0 else (1 if rows % 32 == 0 else 32)")

    if op == "topp":
        start = source.index('                block = T.alloc_ub((1, 128), "float32")')
        end = source.index("                    T.copy(acc, C[pid, vid * 8])", start)
        return source.replace(source[start:end], '''                block = T.alloc_ub((1, 128), "float32")
                other = T.alloc_ub((1, 128), "float32")
                acc = T.alloc_ub((1, 8), "float32")
                with T.Scope("V"):
                    T.copy(A[pid, vid * 8], acc)
                    T.copy(A[pid, 0], block)
                    T.barrier_all()
                    T.copy(A[pid, 128], other)
                    for j in T.serial(7):
                        first = (j + 1) * 16 + vid * 8
                        T.tile.add(acc, acc, block[0, first:first + 8])
                        T.pipe_barrier("V")
                    T.barrier_all()
                    for k in T.serial(n // 256 - 1):
                        T.copy(A[pid, (k + 1) * 256], block)
                        for j in T.serial(8):
                            odd = j * 16 + vid * 8
                            T.tile.add(acc, acc, other[0, odd:odd + 8])
                            T.pipe_barrier("V")
                        T.barrier_all()
                        T.copy(A[pid, (k + 1) * 256 + 128], other)
                        for j in T.serial(8):
                            even = j * 16 + vid * 8
                            T.tile.add(acc, acc, block[0, even:even + 8])
                            T.pipe_barrier("V")
                        T.barrier_all()
                    for j in T.serial(8):
                        last = j * 16 + vid * 8
                        T.tile.add(acc, acc, other[0, last:last + 8])
                        T.pipe_barrier("V")
                    T.barrier_all()
''')

    if op == "ssd":
        return source.replace("scaled = x.view(b, c, q, h, p).float() * weight.permute",
                              "scaled = x.view(b, c, q, h, p) * weight.permute")

    raise ValueError(op)
