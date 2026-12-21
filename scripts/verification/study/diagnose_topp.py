"""Isolate mask errors by moving one additional step at a time to the NPU.

Run with this directory and runner.py on the import path. No performance
evidence is published from this diagnostic.
"""
import subprocess

import experiment
import runner
import topp
import topp_fix
import topp_threshold as threshold


def compare(case, seed):
    import torch

    cpu, expected = threshold.inputs(case, seed)
    x, p, probs, ordered, prefix = (t.npu() for t in cpu)
    amin, gather = [threshold.build(case, v) for v in threshold.variants(case)]

    def errors(value):
        out = value.cpu()
        diff = out.isneginf() != expected.isneginf()
        if not diff.any():
            topp.check(out, expected)
        return int(diff.sum())

    a = errors(amin(x, p, probs, ordered, prefix))
    g = errors(gather(x, p, probs, ordered, prefix))
    c = errors(amin(x, p, probs, ordered, ordered.cumsum(-1) - ordered))
    sorted_npu = probs.sort(-1, descending=True).values
    s = errors(amin(x, p, probs, sorted_npu, sorted_npu.cumsum(-1) - sorted_npu))
    full = topp.build(case, "torch_sort_amin")(x, p).cpu()
    n = errors(full)
    first = int((full[0].isneginf() != expected[0].isneginf()).sum())
    endpoint = errors(topp_fix.build(case, "torch_endpoint_amin")(x, p))
    return [a, g, c, s, n, first, endpoint, int(expected[0].isneginf().sum())]


if __name__ == "__main__":
    if not runner.idle(subprocess.check_output(["npu-smi", "info"], text=True, timeout=10)):
        raise SystemExit("Dedicated 910B2C is not idle")
    experiment.configure()
    print("case seed amin gather +cumsum +sort +softmax full_row0 endpoint ref_mask_row0")
    for case in topp.CASES:
        for seed in (75, 193):
            print(case, seed, *compare(case, seed), flush=True)
