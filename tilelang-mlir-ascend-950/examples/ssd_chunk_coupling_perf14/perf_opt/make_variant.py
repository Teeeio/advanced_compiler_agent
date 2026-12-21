"""Generate a single-change candidate from deployed_baseline.py (task perf14).

Only the three tune factories (row_panel / persistent / half_panel) are edited;
the frozen Stage-3 v3 factory (smoke / Q//BL!=2) stays byte-identical.

Usage:
  python make_variant.py --out SSDChunkCouplingFwdOp_round1_A.py \
      --dual-store WBH_FV
  python make_variant.py --out ... --fixpipe-store WBH_FV
  python make_variant.py --out ... --load NOTALLOC_KEEP
"""

import argparse

BASE = "deployed_baseline.py"
FUNCTION_MARKERS = (
    ("row_panel", "def _ssd_chunk_coupling_kernel_row_panel("),
    ("persistent", "def _ssd_chunk_coupling_kernel_persistent("),
    ("half_panel", "def _ssd_chunk_coupling_kernel_half_panel("),
)


def find_spans(src):
    """Return {name: (start, end)} byte spans of the tune factory bodies."""
    starts = []
    for name, marker in FUNCTION_MARKERS:
        pos = src.find(marker)
        if pos < 0:
            raise SystemExit(f"marker not found: {marker}")
        # include the @functools.lru_cache line right above
        pos = src.rfind("@functools.lru_cache", 0, pos)
        starts.append((pos, name))
    starts.sort()
    spans = {}
    for i, (pos, name) in enumerate(starts):
        end = starts[i + 1][0] if i + 1 < len(starts) else len(src)
        # stop before the next top-level section comment
        cut = src.find("\n# ---------------------------------------------------------------------------\n", pos + 1)
        if cut != -1 and cut < end:
            end = cut + 1
        spans[name] = (pos, end)
    return spans


def patch_calls(segment, target, transform, spans, name):
    """Apply transform(src, i, j) to balanced calls matching target."""
    out = []
    i = 0
    n = len(segment)
    count = 0
    while True:
        j = segment.find(target, i)
        if j < 0:
            out.append(segment[i:])
            break
        # make sure it is a call, not a definition/other token
        k = j + len(target)
        if k >= n or segment[k] != "(":
            out.append(segment[i:k])
            i = k
            continue
        depth = 0
        q = k
        while q < n:
            ch = segment[q]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    break
            q += 1
        assert q < n, f"unbalanced call in {name}"
        call = segment[j:q + 1]
        new_call = transform(call)
        if new_call != call:
            count += 1
        out.append(segment[i:j])
        out.append(new_call)
        i = q + 1
    return "".join(out), count


def add_kwarg(call, kw):
    if kw in call:
        return call
    inner = call[:-1].rstrip()
    if inner.endswith(","):
        return inner + f" {kw})"
    return inner + f", {kw})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dual-store", default=None,
                    help="l2_cache_ctrl hint for UB->GM cb stores (dual_copy)")
    ap.add_argument("--fixpipe-store", default=None,
                    help="l2_cache_ctrl hint for L0C->GM fixpipe stores")
    ap.add_argument("--load", default=None,
                    help="l2_cache_ctrl hint for GM->L1 loads (C_mat/B_mat)")
    ap.add_argument("--paths", default="row_panel,persistent,half_panel")
    args = ap.parse_args()
    wanted = set(args.paths.split(","))

    src = open(args.base).read()
    spans = find_spans(src)
    pieces = []
    cursor = 0
    total = {"dual": 0, "fix": 0, "load": 0}
    for name in sorted(spans, key=lambda k: spans[k][0]):
        start, end = spans[name]
        seg = src[start:end]
        if name in wanted:
            if args.dual_store:
                seg, c = patch_calls(
                    seg, "T.dual_copy",
                    lambda call: add_kwarg(call, f'l2_cache_ctrl="{args.dual_store}"')
                    if "cb[" in call else call,
                    spans, name)
                total["dual"] += c
            if args.fixpipe_store:
                seg, c = patch_calls(
                    seg, "T.copy",
                    lambda call: add_kwarg(call, f'l2_cache_ctrl="{args.fixpipe_store}"')
                    if ("cb[" in call and "C_mat[" not in call and "B_mat[" not in call)
                    else call,
                    spans, name)
                total["fix"] += c
            if args.load:
                seg, c = patch_calls(
                    seg, "T.copy",
                    lambda call: add_kwarg(call, f'l2_cache_ctrl="{args.load}"')
                    if ("C_mat[" in call or "B_mat[" in call) else call,
                    spans, name)
                total["load"] += c
        pieces.append(src[cursor:start])
        pieces.append(seg)
        cursor = end
    pieces.append(src[cursor:])
    new_src = "".join(pieces)
    open(args.out, "w").write(new_src)
    print(f"wrote {args.out}: {total}")


if __name__ == "__main__":
    main()
