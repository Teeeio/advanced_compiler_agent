#!/usr/bin/env python
"""Use the installed OpenTileAS and its supported --ccec extension point."""
import os
from pathlib import Path
import sys
root = Path(__file__).resolve().parent
real = os.environ["OTAS_REAL"]
assert sys.argv[1].endswith(".opentileir.mlir")
os.environ["OTAS_GRAPH"] = sys.argv[1]
os.execv(real, [real, *sys.argv[1:], "--save-temps", "--ccec="+str(root/"emit.py")])
