"""Generate perf17 L2 cache hint candidate from the frozen baseline (256677b3).

Only adds ``l2_cache_ctrl`` to C/B GM->L1 reads in the three tuned factories:
  * row_panel : C NOTALLOC_KEEP, B NOTALLOC_KEEP
  * persistent: C NOTALLOC_KEEP, B NOTALLOC_KEEP
  * half_panel: C NOTALLOC_KEEP, B NORMAL_PREF
Everything else (v3 factory, compute, masks, zero fill, outputs, grid) is
untouched.

Usage: python make_l2_hints.py
"""
import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE / "deployed_baseline.py"
OUT = HERE / "l2_hints.py"
BASE_SHA = "256677b33fa1336f5651c1d0a958058acf8541846de331dceaeaf0e44e01949e"

HINTS = {
    "_ssd_chunk_coupling_kernel_row_panel": ("NOTALLOC_KEEP", "NOTALLOC_KEEP"),
    "_ssd_chunk_coupling_kernel_persistent": ("NOTALLOC_KEEP", "NOTALLOC_KEEP"),
    "_ssd_chunk_coupling_kernel_half_panel": ("NOTALLOC_KEEP", "NORMAL_PREF"),
}
EXPECTED = {
    ("_ssd_chunk_coupling_kernel_row_panel", "C"): 2,
    ("_ssd_chunk_coupling_kernel_row_panel", "B"): 2,
    ("_ssd_chunk_coupling_kernel_persistent", "C"): 2,
    ("_ssd_chunk_coupling_kernel_persistent", "B"): 2,
    ("_ssd_chunk_coupling_kernel_half_panel", "C"): 5,
    ("_ssd_chunk_coupling_kernel_half_panel", "B"): 6,
}


def main():
    sha = hashlib.sha256(BASE.read_bytes()).hexdigest()
    if sha != BASE_SHA:
        raise SystemExit(f"baseline sha mismatch: {sha} != {BASE_SHA}")
    lines = BASE.read_text(encoding="utf-8").splitlines(keepends=True)
    cur = None
    counts = {}
    for i, line in enumerate(lines):
        if line.startswith("def _ssd_chunk_coupling_kernel_"):
            cur = line.split("(")[0][len("def "):]
        if cur not in HINTS:
            continue
        s = line.strip()
        is_c = s.startswith("T.copy(C_mat")
        is_b = s.startswith("T.copy(B_mat")
        if not (is_c or is_b):
            continue
        if "l2_cache_ctrl" in s:
            raise SystemExit(f"line {i+1}: already has l2_cache_ctrl: {s}")
        if not s.endswith(")"):
            raise SystemExit(f"line {i+1}: unexpected line format: {s}")
        which = "C" if is_c else "B"
        hint = HINTS[cur][0 if which == "C" else 1]
        body = line.rstrip("\n")
        indent = body[: len(body) - len(body.lstrip())]
        new = body.rstrip()[:-1] + f', l2_cache_ctrl="{hint}")'
        lines[i] = new + "\n"
        counts[(cur, which)] = counts.get((cur, which), 0) + 1
    if counts != EXPECTED:
        raise SystemExit(f"replacement counts mismatch:\n got={counts}\n exp={EXPECTED}")
    OUT.write_text("".join(lines), encoding="utf-8")
    print(f"wrote {OUT.name}; replacements: {counts}")


if __name__ == "__main__":
    main()
