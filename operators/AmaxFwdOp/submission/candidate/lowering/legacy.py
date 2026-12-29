#!/usr/bin/env python
"""Final OpenTileAS lowering experiments. Keep the original and actual LLVM inputs."""
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import dma
import mlp
import short
import vf4


def lower(ir, graph, mode):
    # All independent contrasts take the same OpenTileIR input.
    if mode.startswith(("read_","reduce_")):
        part, source = mode.split("_",1)
        assert sha256(graph).hexdigest() in (short.LONG,short.PLANES)
        ir, stats = lower(ir, graph, source)
        # Timing diagnostics only. Keep the original transfer offsets, loop
        # bounds, MTE2 events, output ABI and final pipe-all drain.
        omit = ["@llvm.hivm.MOV.UB.TO.OUT.",".FLAG.IMM(i64 1, i64 5,"]
        if part=="read":
            omit.append("call ptc_simdvf")
        ir = "".join(s for s in ir.splitlines(keepends=True)
                     if not ("call " in s and any(token in s for token in omit)))
        return ir, stats
    assert mode in ("stock", "bulk", "stripe", "vf4", "bulk4", "stripe4",
                    "fused", "interleave", "overlap","stream","bank","mixed",
                    "tight","lanes","scatter","steady","cold","coldlane","phase","phase28",
                    "tail","taillane","tailplain")
    inline = unrolled = moved = 0
    split = mode in ("tail","taillane","tailplain")
    cold = mode in ("cold","coldlane","phase","phase28","tail","taillane")
    four = mode in ("phase","phase28")
    if split:
        mode = "lanes" if mode=="taillane" else "tight"
    elif cold:
        mode = "tight" if mode=="cold" else "steady" if mode=="phase28" else "lanes"
    if mode in ("tight","lanes","scatter","steady"):
        sig = sha256(graph).hexdigest()
        if sig == mlp.GRAPH:
            ir, inline = mlp.transform(ir,graph)
        elif sig in (short.HBF,short.HFP):
            ir, inline = short.transform(ir,graph,hidden=True)
            if sig == short.HBF and mode!="tight":
                ir, moved = dma.transform(ir,"stripe")
        else:
            a,b = {"tight":(24,26), "lanes":(24,26), "scatter":(22,28), "steady":(28,26)}[mode]
            ir, inline = short.transform(ir,graph,groups=a if sig==short.LONG else b,
                                         phase=four and sig==short.PLANES, split=split and sig==short.LONG)
            if four and sig==short.PLANES:
                moved = 4
            if sig == short.LONG and mode in ("lanes","scatter"):
                ir, moved = dma.transform(ir,"stripe")
        assert inline
        if cold:
            ir = dma.bypass(ir)
    if mode in ("stream","bank","mixed"):
        ir, inline = short.transform(ir, graph, hidden=True)
        if inline and (mode=="bank" or (mode=="mixed" and sha256(graph).hexdigest()==short.HBF)):
            ir, moved = dma.transform(ir, "stripe")
        if not inline:
            ir, inline = short.transform(ir,graph)
    if mode in ("fused", "interleave", "overlap"):
        ir, inline = short.transform(ir, graph)
    if not inline and mode in ("vf4", "bulk4", "stripe4", "overlap"):
        ir, unrolled = vf4.transform(ir)
    if mode in ("bulk", "bulk4", "stripe", "stripe4", "overlap") or (mode=="interleave" and inline):
        ir, moved = dma.transform(ir, "bulk" if mode.startswith("bulk") else "stripe")
    return ir, dict(fused=inline, vf4=unrolled, dma=moved)


if __name__ == "__main__":
    args = sys.argv[1:]
    mode = os.environ["OTAS_EXPERIMENT"]
    graph = Path(os.environ["OTAS_GRAPH"]).read_bytes()
    sig = sha256(graph).hexdigest()
    root = Path(os.environ["OTAS_LOG"])/sig
    root.mkdir(parents=True, exist_ok=True)
    raw = Path(args[args.index("-c")+1])
    binary = Path(args[args.index("-o")+1])
    assert raw.suffix == ".ll" and binary.name=="_amax.o"
    before = raw.read_text()
    (root/"before.ll").write_text(before)
    (root/"input.mlir").write_bytes(graph)
    for mlir in raw.parent.glob("*.mlir"):
        if not mlir.name.endswith(".opentileir.mlir"):
            (root/mlir.name).write_bytes(mlir.read_bytes())
    after, stats = lower(before, graph, mode)
    if after != before:
        raw.write_text(after)
    (root/"after.ll").write_text(after)
    with (root/"compiler.log").open("w") as log:
        run = subprocess.run([os.environ["CCEC_REAL"], *args], stdout=log, stderr=subprocess.STDOUT)
    if run.returncode:
        print((root/"compiler.log").read_text(errors="replace")[:1400], file=sys.stderr)
        raise SystemExit(run.returncode)
    stats.update(mode=mode, input=sig, original=sha256(before.encode()).hexdigest(),
                 actual=sha256(after.encode()).hexdigest(), npubin=sha256(binary.read_bytes()).hexdigest())
    (root/"pass.json").write_text(json.dumps(stats,indent=2))
