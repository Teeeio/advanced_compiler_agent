"""Single-case diagnosis only. Never send these comparisons to the ledger.

Run with study/ and its parent on PYTHONPATH in an authorized idle container:
    python diagnose_stable.py llama-8b-b1-fp32 75
"""
import argparse
import subprocess

import experiment
import runner
import topp_stable as study


def compare(case, seed):
    import torch

    (x, p), expected = study.inputs(case, seed)
    capability = torch.backends.cpu.get_cpu_capability()
    lanes = 16 if capability == "AVX512" else 8
    print("CPU", capability, "lanes", lanes, case, seed, flush=True)
    logits, cutoff = x.npu(), p.npu()
    reference = x.float().softmax(-1)
    for label, probs in (("host_replay", study._probabilities(x, lanes)),
                         ("npu_replay", study._probabilities(logits, lanes).cpu())):
        ordered = probs.sort(-1, descending=True).values
        prefix = ordered.cumsum(-1) - ordered
        boundary = ordered.masked_fill(prefix >= p[:, None], torch.inf).amin(-1, keepdim=True)
        masked = probs < boundary
        print(label, "prob_diff", int((probs != reference).sum()),
              "scale_diff_rows", int((probs.amax(-1) != reference.amax(-1)).sum()),
              "mask_diff_cpu_prefix", int((masked != expected.isneginf()).sum()), flush=True)
    for variant in study.variants(case):
        out = study.build(case, variant)(logits, cutoff).cpu()
        diff = out.isneginf() != expected.isneginf()
        print(variant, "row0", int(diff[0].sum()), "other", int(diff[1:].sum()),
              "byte_diff", int((out.view(torch.uint8) != expected.view(torch.uint8)).sum()), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("case", choices=study.CASES)
    parser.add_argument("seed", type=int, choices=(75, 193))
    args = parser.parse_args()
    if not runner.idle(subprocess.check_output(["npu-smi", "info"], text=True, timeout=10)):
        raise SystemExit("Dedicated 910B2C is not idle")
    experiment.configure()
    compare(args.case, args.seed)
