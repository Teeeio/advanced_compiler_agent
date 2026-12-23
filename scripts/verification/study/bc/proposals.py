DECISIONS = {
    "add": ("flat2048", [3, 7, 10, 29],
            "等形 FP32 的 4096 分块胜过 2048，展平至 8192 也未稳定获益。保留 4096，每个子核交错处理两行，尝试让第二行读取和第一行加法重叠，同时比四行方案保留更多并行核块。"),
    "rms": ("w1024", [14, 29],
            "两次同例复验中 512 列均比 256 列快。保留已测的 512 列 FP32 平方和归约，结合整行权重和回写，尝试同时减少两段循环和搬运同步。"),
    "amax": ("w256", [11, 29],
             "两次 256 列复验都仅略快，均保留基线。尝试 1024 列将每平面读取降到四片，转换和最大值之间只同步向量流水线。BF16 显式主缓冲共 160 KiB。"),
    "minp": ("split4", [12, 29],
             "混合版两次比 masked_fill 慢约 130 微秒，当前归约约 154 微秒。改成每子核八段、每行六段，64 行仍有 24 个核块。扩大列块至可整除的 1336 列，使每段读取从十二分段方案的 167 次降至 16 次。"),
    "topp": ("w384", [11, 29],
             "两次复验均支持在内核做顺序累加。保留 16 路及各路次序，将首块单独处理，避免逐次判首项。每行分八块，尝试减少搬运和跨流水线同步。"),
    "ssd": (None, [15, 29],
            "已有两次复验支持融合衰减与步长，三个候选均保留该内核。现有记录未比较矩阵布局或缩放方式，保留三项提名。"),
}


def transform(op: str, source: str) -> str:
    if op == "add":
        return (source.replace("m * n // (width * 2)", "m * n // (width * 4)")
                .replace("r = (pid * 2 + vid) // (n // width)",
                         "r = pid // (n // width) * 4 + vid")
                .replace("j = (pid * 2 + vid) %", "j = pid %")
                .replace('                with T.Scope("V"):', '''                x1 = T.alloc_ub((1, width), kind)
                y1 = T.alloc_ub((1, width), kind)
                z1 = T.alloc_ub((1, width), kind)
                with T.Scope("V"):''')
                .replace('''                    T.tile.add(z, x, y)
                    T.barrier_all()
                    T.copy(z, C[r, j])''', '''                    T.copy(A[r + 2, j], x1)
                    T.copy(B[(r + 2) * step, j], y1)
                    T.tile.add(z, x, y)
                    T.barrier_all()
                    T.tile.add(z1, x1, y1)
                    T.copy(z, C[r, j])
                    T.barrier_all()
                    T.copy(z1, C[r + 2, j])'''))

    if op == "rms":
        start = source.index("                    for k in T.serial(n // block):")
        end = source.index("\n\n        return main", start)
        return (source.replace('width = int(variant.rsplit("_", 1)[1])', 'width = 512')
                .replace("T.alloc_ub((1, block),", "T.alloc_ub((1, n),")
                .replace(source[start:end], '''                    T.copy(W[0, 0], w)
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
                        T.barrier_all()'''))

    if op == "amax":
        return (source.replace("width = WIDTHS[variant]", "width = 1024")
                .replace("T.copy(A[row, col], tile)",
                         "T.copy(A[row, col], tile)\n                            T.barrier_all()")
                .replace('''                        T.barrier_all()
                        T.tile.max(acc, acc, tile)''', '''                            T.pipe_barrier("V")
                        T.tile.max(acc, acc, tile)'''))

    if op == "minp":
        return (source.replace("16 complete segments", "8 complete segments")
                .replace("parts = 1 if rows % 32 == 0 else 32",
                         "parts = 6 if rows % 32 == 0 and vocab % 48 == 0 else 32")
                .replace("range(8, 257, 8)", "range(8, 1537, 8)")
                .replace("T.Kernel(m // 32", "T.Kernel(m // 16")
                .replace("(cid * 2 + vid) * 16", "(cid * 2 + vid) * 8")
                .replace("T.alloc_ub((16,", "T.alloc_ub((8,"))

    if op == "topp":
        start = source.index('                block = T.alloc_ub((1, 128), "float32")')
        end = source.index("                    T.copy(acc, C[pid, vid * 8])", start)
        return source.replace(source[start:end], '''                block = T.alloc_ub((1, n // 8), "float32")
                acc = T.alloc_ub((1, 8), "float32")
                with T.Scope("V"):
                    T.copy(A[pid, vid * 8], acc)
                    T.copy(A[pid, 0], block)
                    T.barrier_all()
                    for j in T.serial(n // 128 - 1):
                        first = (j + 1) * 16 + vid * 8
                        T.tile.add(acc, acc, block[0, first:first + 8])
                        T.pipe_barrier("V")
                    T.barrier_all()
                    for k in T.serial(7):
                        T.copy(A[pid, (k + 1) * (n // 8)], block)
                        T.barrier_all()
                        for j in T.serial(n // 128):
                            start = j * 16 + vid * 8
                            T.tile.add(acc, acc, block[0, start:start + 8])
                            T.pipe_barrier("V")
                        T.barrier_all()
''')

    raise ValueError(op)
