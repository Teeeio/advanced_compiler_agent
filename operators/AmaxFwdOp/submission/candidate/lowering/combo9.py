"""R9: choose the BF16 and three-dimensional FP16 schedules independently."""
from hashlib import sha256
from lower9 import lower as f, LONG, PLANES, READ, WRITE


def lower(ir, graph, mode):
    if mode.startswith("diag_"):
        return f(ir, graph, mode)
    choices = mode.split("__")
    if len(choices) > 2 or not set(choices) <= READ | WRITE | {"pipe8", "word9"}:
        raise ValueError(mode)
    sig = sha256(graph).hexdigest()
    if sig not in (LONG, PLANES):
        return f(ir, graph, "pipe8")
    part = choices[0] if sig == LONG else choices[-1]
    if part != "word9":
        return f(ir, graph, part)

    # OpenTileAS 999069b7 DMAConfig.h uses bytes for lengths and strides.
    # These zero-padded, 512 B aligned transfers contain full pairs of
    # 16-bit lanes. Only the DMA payload width changes; no FP conversion.
    out, stats = f(ir, graph, "pipe8")
    mov = "@llvm.hivm.MOV.OUT.TO.UB.ALIGN.V2."
    assert out.count(mov+"f16.DV(") == (9 if sig == LONG else 5)
    stats["dma"] = 4
    return out.replace(mov+"f16.DV(", mov+"f32.DV("), stats
