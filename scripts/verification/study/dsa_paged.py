"""DSAPagedFwdOp。原始 656 字节物理缓存，设备端精确查表解码 E4M3FN。"""
from functools import cache
import random
from zlib import crc32


OP = "DSAPagedFwdOp"
CASES = {
    name: dict(shape=[pages, 64, 656], other_shape=[len(lengths), s, heads, 576],
               lengths=lengths, width=width, topk=2048, dtype="bfloat16", backend="torch")
    for name, pages, width, s, heads, lengths in (
        ("ds-v32-tp2-1k", 1056, 22, 1, 64, [1366] * 24 + [1365] * 24),
        ("ds-v32-32k", 32768, 512, 1, 128, [32768] * 64),
        ("ds-v32-mtp-128k", 32768, 2048, 2, 128, [131072] * 16),
    )
}


def _attend(q, value, rope, valid):
    import torch

    key = torch.cat((value, rope), -1)
    scores = torch.einsum("bshd,bskd->bshk", q.float(), key) * q.shape[-1]**-.5
    scores = scores.masked_fill(~valid[:, :, None, :], -torch.inf)
    weights = scores.softmax(-1).nan_to_num(0.)
    return torch.einsum("bshk,bskd->bshd", weights, value), scores.logsumexp(-1), weights


def _accepted(out, expected):
    import torch

    for actual, ref in zip(out, expected, strict=True):
        if actual.dtype != ref.dtype or actual.shape != ref.shape:
            return False
        dead = torch.isneginf(actual) & torch.isneginf(ref)
        error = (actual.float() - ref.float()).abs().masked_fill(dead, 0)
        if not (error <= ref.dsa_bound).all():
            return False
    return True


def inputs(case, seed):
    import torch

    cfg = CASES[case]
    pages, page, _ = cfg["shape"]
    b, s, h, d = cfg["other_shape"]
    width, topk = cfg["width"], cfg["topk"]
    # DSAPagedCall 的 cache 私有流同时生成查询、潜变量和 RoPE。仅替换这条流的种子。
    gen = torch.Generator(device="cpu").manual_seed(seed ^ crc32(b"DSAPagedCall:cache"))
    q = torch.randn(cfg["other_shape"], generator=gen).bfloat16()
    kv = torch.empty(cfg["shape"], dtype=torch.uint8)
    for rows in kv.split((1 << 26) // (page * 512)):
        latent = torch.randn(len(rows), page, 4, 128, generator=gen)
        scales = latent.abs().amax(-1).clamp_min(1e-4) / 448.
        codes = (latent / scales[..., None]).to(torch.float8_e4m3fn)
        rope = torch.randn(len(rows), page, 64, generator=gen)
        rows[..., :512] = codes.flatten(-2).view(torch.uint8)
        rows[..., 512:528] = scales.view(torch.uint8)
        rows[..., 528:] = rope.bfloat16().view(torch.uint8)
        del latent, scales, codes, rope

    # manifest 的页表和可见位置使用各自的固定流。三项均满足 pages == b * width。
    rng = random.Random(1235 ^ crc32(b"DSAPagedFwdOp:block_table"))
    table = torch.tensor(rng.sample(range(pages), b * width), dtype=torch.int32).view(b, width)
    lengths = torch.tensor(cfg["lengths"], dtype=torch.int32)
    rng = random.Random(1235 ^ crc32(b"DSAPagedFwdOp:indices"))
    picked = []
    for length in cfg["lengths"]:
        for j in range(s):
            visible = length - s + j + 1
            slots = rng.sample(range(visible), min(topk, visible))
            picked.append(slots + [-1] * (topk - len(slots)))
    indices = torch.tensor(picked, dtype=torch.int32).view(b, s, topk)

    # 与 DSAPagedCall.verification 一致。只切独立请求，保留整个 2048 键轴。
    target = torch.empty(b, s, h, 512, dtype=q.dtype), torch.empty(b, s, h, dtype=torch.float32)
    for ref in target:
        ref.dsa_bound = torch.empty_like(ref, dtype=torch.float32)
    controls = [(torch.empty_like(target[0]), torch.empty_like(target[1])) for _ in range(2)]
    for i in range(0, b, 8):
        part = slice(i, i + 8)
        query, pos = q[part], indices[part].long()
        valid = (pos >= 0) & (pos < lengths[part, None, None])
        slot = pos.masked_fill(~valid, 0)
        physical = table[part].long().gather(1, (slot // page).flatten(1)).view_as(slot)
        rows = kv.flatten(0, 1)[physical * page + slot % page]
        codes = rows[..., :512].contiguous().view(torch.float8_e4m3fn).float()
        scales = rows[..., 512:528].contiguous().view(torch.float32)
        value = (codes.unflatten(-1, (4, 128)) * scales[..., None]).flatten(-2)
        rope = rows[..., 528:].contiguous().view(torch.bfloat16).float()
        exact = _attend(query, value, rope, valid)
        rounded_value = value.bfloat16().float()
        rounded = _attend(query, rounded_value, rope, valid)
        weights, magnitude = rounded[2], rounded_value.abs()
        key = torch.cat((rounded_value, rope), -1).abs()
        dot = torch.einsum("bshd,bskd->bshk", query.float().abs(), key)
        delta = weights * (d**-.5 * d * 2**-23 * dot)
        shift = delta.sum(-1)
        spread = torch.einsum("bshk,bskd->bshd", weights, magnitude)
        scored = torch.einsum("bshk,bskd->bshd", delta, magnitude)
        relative = 2**-8 + 2**-20 + 3 * topk * 2**-23
        drift = (rounded[0] - exact[0]).abs() + spread * (relative + shift[..., None]) + scored
        target[0][part], target[1][part] = exact[:2]
        target[0].dsa_bound[part] = drift * (1 + 2**-8) + 2**-7 * exact[0].abs()
        target[1].dsa_bound[part] = (rounded[1] - exact[1]).abs() + shift + topk * 2**-23 + 2**-20
        # 第一块的索引改成 -1 等价于在注意力前屏蔽相同槽。只清选中 RoPE 等价于清整池。
        dropped = valid.clone()
        dropped[..., :64] = False
        controls[0][0][part], controls[0][1][part] = _attend(query, value, rope, dropped)[:2]
        controls[1][0][part], controls[1][1][part] = _attend(query, value, torch.zeros_like(rope), valid)[:2]
    for name, bad in zip(("first-key-block-dropped", "rope-zeroed"), controls):
        if _accepted(bad, target):
            raise AssertionError(f"DSA negative control accepted: {name}")
    return (q, kv, table, lengths, indices), target


@cache
def _table(device):
    import torch

    # 设备只接收固定的 256 项 FP32 字典。每次测量均含原始字节取页、查表和缩放。
    return torch.arange(256, dtype=torch.uint8, device="cpu").view(torch.float8_e4m3fn).float().to(device)


def build(case, variant):
    import torch

    if variant not in variants(case):
        raise ValueError(variant)

    def run(q, kv, block_table, lengths, indices):
        b, s, h, d = q.shape
        page, topk = kv.shape[1], indices.shape[-1]
        valid = (indices >= 0) & (indices < lengths[:, None, None])
        slots = indices.masked_fill(~valid, 0)
        pages = block_table.gather(1, (slots // page).flatten(1).long()).reshape_as(slots)
        physical = (pages * page + slots % page).flatten().long()
        rows = kv.flatten(0, 1).index_select(0, physical)
        codes = rows[:, :512].flatten().int()
        scales = rows[:, 512:528].contiguous().view(torch.float32)
        rope = rows[:, 528:].contiguous().view(torch.bfloat16).float().view(b * s, topk, 64)
        latent = _table(q.device).index_select(0, codes).view(-1, 4, 128)
        value = (latent * scales[..., None]).view(b * s, topk, 512)
        del rows, codes, latent, scales
        query = q.flatten(0, 1).float()
        if variant == "torch_dsa_join":
            key = torch.cat((value, rope), -1)
            scores = torch.bmm(query, key.transpose(1, 2))
        else:
            scores = torch.bmm(query[..., :512], value.transpose(1, 2))
            scores += torch.bmm(query[..., 512:], rope.transpose(1, 2))
        scores = (scores * d**-.5).masked_fill(~valid.view(-1, 1, topk), -torch.inf)
        probs = scores.softmax(-1).nan_to_num(0.)
        return torch.bmm(probs, value).view(b, s, h, 512).to(q.dtype), scores.logsumexp(-1).view(b, s, h)

    return run


def variants(case):
    return {
        "torch_dsa_join": "按原页表读取 656 字节缓存行，查表反量化后拼接 576 列计算分数",
        "torch_dsa_split": "同一缓存按 512 列潜变量和 64 列 RoPE 分别点积后合并分数",
    }


def check(out, expected):
    if not _accepted(out, expected):
        raise AssertionError("DSA output or LSE exceeds the original elementwise bound")
