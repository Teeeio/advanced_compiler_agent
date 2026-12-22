"""六个固定候选，保留起点入口、输入和判定规则。"""

NOTES = {
    "add": "每个向量子核用两套缓冲区处理两片独立的 4096 元素数据，让第二片读入与第一片计算、第一片回写与第二片计算有机会重叠。",
    "rms": "保留 256 列的平方和归约，归一化阶段一次载入整行权重并逐行处理 4096 列，减少分片搬运与同步。",
    "amax": "把每片列宽从 128 增至 1024，保留 16 行及 FP32 最大值归约，把每行的分片数从 32 降至 4。",
    "minp": "每行切成 12 个等长段，64 行时可分给 48 个向量子核处理，再按原逻辑合并段最大值。",
    "topp": "按原顺序展开每个 128 元素块的八次分路累加，仅在第一组判断是否跳过已载入的首项，减少串行循环和分支。",
    "ssd": "将批量矩阵乘改写为先算 B 的转置乘缩放后的 X 再转置结果，使输入转置落到列数较少的 B 上。",
}


def transform(op: str, source: str) -> str:
    if op == "add":
        source = source.replace(
            "m * n // (width * 2)", "m * n // (width * 4)"
        ).replace(
            "r = (pid * 2 + vid) // (n // width)",
            "r = (pid * 2 + vid) // (n // width) * 2",
        ).replace(
            "                with T.Scope(\"V\"):",
            """                x2 = T.alloc_ub((1, width), kind)
                y2 = T.alloc_ub((1, width), kind)
                z2 = T.alloc_ub((1, width), kind)
                with T.Scope("V"):""",
        )
        return source.replace(
            """                    T.tile.add(z, x, y)
                    T.barrier_all()
                    T.copy(z, C[r, j])""",
            """                    T.tile.add(z, x, y)
                    T.copy(A[r + 1, j], x2)
                    T.copy(B[(r + 1) * step, j], y2)
                    T.barrier_all()
                    T.copy(z, C[r, j])
                    T.tile.add(z2, x2, y2)
                    T.barrier_all()
                    T.copy(z2, C[r + 1, j])""",
        )
    if op == "rms":
        source = source.replace("T.alloc_ub((1, block),", "T.alloc_ub((1, n),")
        return source.replace(
            """                    for k in T.serial(n // block):
                        T.copy(W[0, k * block], w)
                        T.barrier_all()
                        T.tile.cast(wf, w, "CAST_NONE", block)
                        T.barrier_all()
                        for i in T.serial(8):
                            T.copy(A[row + i, k * block], src)
                            T.barrier_all()
                            T.tile.cast(values, src, "CAST_NONE", block)
                            T.barrier_all()
                            T.tile.mul(scaled, values, inv[i])
                            T.barrier_all()
                            T.tile.mul(values, scaled, wf)
                            T.barrier_all()
                            T.tile.cast(dst, values, "CAST_RINT", block)
                            T.barrier_all()
                            T.copy(dst, C[row + i, k * block])
                            T.barrier_all()""",
            """                    T.copy(W[0, 0], w)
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
                        T.barrier_all()""",
        )
    if op == "amax":
        return source.replace('"tl_amax_128": 128', '"tl_amax_128": 1024')
    if op == "minp":
        return source.replace(
            "    parts = 1 if rows % 32 == 0 else 32",
            "    parts = 12 if rows % 32 == 0 else 32",
        )
    if op == "topp":
        lines = ["                        if k > 0:"]
        for j in range(8):
            indent = " " * (28 if j == 0 else 24)
            lines.extend([
                f"{indent}start{j} = {j * 16} + vid * 8",
                f"{indent}T.tile.add(acc, acc, block[0, start{j}:start{j} + 8])",
                f'{indent}T.pipe_barrier("V")',
            ])
        return source.replace(
            """                        for j in T.serial(8):
                            if k * 8 + j > 0:
                                start = j * 16 + vid * 8
                                T.tile.add(acc, acc, block[0, start:start + 8])
                                T.pipe_barrier("V")""",
            "\n".join(lines),
        )
    if op == "ssd":
        return source.replace(
            """        result = torch.bmm(scaled.view(b * c, q, h * p).transpose(1, 2), mat.view(b * c, q, n).float())
        return result.view(b, c, h, p, n)""",
            """        result = torch.bmm(mat.view(b * c, q, n).float().transpose(1, 2), scaled.view(b * c, q, h * p))
        return result.view(b, c, n, h, p).permute(0, 1, 3, 4, 2)""",
        )
    raise ValueError(op)
