"""Separate compatibility diagnostics. No timing comparison, queue or knowledge publication."""
import csv
import hashlib
from importlib.metadata import version
import subprocess
import sys
from pathlib import Path


def main(mode, path):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from runner import idle

    if not idle(subprocess.check_output(["npu-smi", "info"], text=True, timeout=10)):
        raise RuntimeError("expected a single healthy idle 910B2C")
    import torch
    import torch_npu

    torch.set_num_threads(8)
    cann = torch_npu.utils.get_cann_version(module="CANN")
    if torch.npu.device_count() != 1 or torch.npu.get_device_name(0) != "Ascend910B2C" or cann != "9.0.0":
        raise RuntimeError("unexpected platform")
    fft = mode == "fft"
    if fft:
        import fft_double
        modules = (fft_double,)
        required = {"torch": "2.10.0", "torch-npu": "2.10.0"}
    else:
        import delta_fla
        import gla_fla
        modules = (delta_fla,) if mode == "zero" else (gla_fla, delta_fla)
        required = {"torch": "2.7.1", "torch-npu": "2.7.1", "triton-ascend": "3.2.1", "fla-core": "0.5.2"}
    for name, expected in required.items():
        if version(name).split("+")[0] != expected:
            raise RuntimeError(f"unexpected {name} version")

    if mode in ("fla", "zero"):
        path.with_suffix(".tensors").mkdir()
    with path.open("x", encoding="utf8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["op", "case", "seed", "implementation", "status", "stage", "error", "max_output", "max_state",
                         "tensor_sha256"])
        for mod in modules:
            cases = mod.SMOKE if mode == "smoke" else mod.CASES
            for case in cases:
                if mode == "zero" and (mod.CASES[case]["initial"] or mod.CASES[case]["shape"][1] == 1):
                    continue
                for seed in (75, 193):
                    if mode == "smoke" and seed == 193:
                        continue
                    args, ref = mod.inputs(case, seed)
                    for name in (mod.variants(case) if fft else ("fla_zero" if mode == "zero" else "fla",)):
                        print("RUN", mod.OP, case, seed, name, flush=True)
                        digest = ""
                        stage, err, maxima = "transfer", "", ["", ""]
                        try:
                            inputs = [x if x is None or i in getattr(mod, "CPU_INPUTS", ()) else x.npu()
                                      for i, x in enumerate(args)]
                            if mode == "zero":
                                # FLA 0.5.2 initializes the absent state to FP32 zeros.
                                # Only change the oracle invocation. Preserve None for both candidates.
                                inputs[4] = torch.zeros_like(ref[1], device="npu")
                            stage = "compute"
                            out = (mod.build(case, name)(*inputs),) if fft else mod.oracle(case, *inputs)
                            torch.npu.synchronize()
                            stage = "return"
                            if not all(x.device.type == "npu" for x in out):
                                raise ValueError("output not on device")
                            actual = tuple(x.cpu() for x in out)
                            stage = "compare"
                            for i, (a, b) in enumerate(zip(actual, (ref,) if fft else ref, strict=True)):
                                maxima[i] = (a - b).abs().max().item()
                            mod.check(actual[0] if fft else actual, ref)
                            status = "matched"
                        except Exception as exc:
                            status = "mismatch" if stage == "compare" and isinstance(exc, AssertionError) else "error"
                            err = type(exc).__name__
                            print("DETAIL", err, str(exc).replace("\n", " ")[:300], flush=True)
                        if mode in ("fla", "zero") and status == "matched":
                            dest = path.with_suffix(".tensors") / f"{mod.OP}-{case}-{seed}.pt"
                            torch.save((args, actual), dest)
                            with dest.open("rb") as stream:
                                digest = hashlib.file_digest(stream, "sha256").hexdigest()
                        writer.writerow([mod.OP, case, seed, name, status, stage, err, *maxima, digest])
                        f.flush()
                        print("DONE", status, stage, err, flush=True)
    print("END", mode, flush=True)


if __name__ == "__main__":
    if sys.argv[1] not in ("fft", "smoke", "fla", "zero"):
        raise SystemExit("expected fft, smoke, fla or zero and a new output path")
    main(sys.argv[1], Path(sys.argv[2]))
