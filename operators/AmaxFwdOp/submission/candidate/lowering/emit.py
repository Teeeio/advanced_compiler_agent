#!/usr/bin/env python
from pathlib import Path
from hashlib import sha256
import sys, subprocess, json, os
from combo9 import lower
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
