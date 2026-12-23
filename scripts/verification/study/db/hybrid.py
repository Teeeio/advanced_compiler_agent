"""D 组混合实现，仅用于冻结的 128256 列词表和 G=1 状态计算。"""
if "." in (__package__ or ""):
    from ..bc import proposals
else:
    from bc import proposals


MENU = {
    "minp": {
        "split12wide": "保留每子核八段、每块 1336 列。每行从六段增至十二段，增加并行核块，减少串行搬运。",
        "split24wide": "每行分二十四段，每段只读四块。检验额外并行度是否能抵消框架合并更多分段的开销。",
    },
    "topp": {
        "lane4": "保持十六路顺序累加，把八块改为四块，减少跨流水线同步和搬运次数。",
        "lane8keep": "保留八块顺序累加，对本组有限概率前缀直接比较并统计保留项，省去框架掩码取反。",
    },
    "ssd": {
        "flat_scale": "按输入顺序整理衰减权重，展平为二维广播缩放。连续化计入总耗时，矩阵乘保持 FP32。",
        "vector_decay": "保留载入、标量读取和写回的全屏障，只在连续向量计算间改用向量屏障，减少衰减内核同步。",
    },
}


def transform(op, name, source):
    if op == "minp":
        parts = {"split12wide": 12, "split24wide": 24}[name]
        return proposals.transform(op, source).replace(
            "parts = 6 if rows % 32 == 0 and vocab % 48 == 0",
            f"parts = {parts} if rows % 32 == 0 and vocab % {parts * 8} == 0",
        )

    if op == "topp":
        code = proposals.transform(op, source)
        if name == "lane4":
            return (code.replace("n // 8", "n // 4")
                    .replace("n // 128", "n // 64").replace("T.serial(7)", "T.serial(3)"))
        if name == "lane8keep":
            return code.replace("""        remove = prefix >= p[:, None]
        count = (~remove).sum""", """        count = (prefix < p[:, None]).sum""")

    if op == "ssd":
        if name == "flat_scale":
            return source.replace(
                "scaled = x.view(b, c, q, h, p).float() * weight.permute(0, 2, 3, 1).unsqueeze(-1)",
                """scale = weight.permute(0, 2, 3, 1).contiguous().view(-1, 1)
        scaled = x.view(-1, p) * scale""",
            )
        if name == "vector_decay":
            code = source.replace("x.view(b, c, q, h, p).float()", "x.view(b, c, q, h, p)")
            start = code.index("                    T.tile.add(diff, a, neg[q - 1])")
            end = code.index("                    T.tile.mul(clipped, w, dt)")
            return code[:start] + code[start:end].replace("T.barrier_all()", 'T.pipe_barrier("V")') + code[end:]

    raise ValueError((op, name))
