"""Run the two additional sampling distribution checks on the full manifest inputs."""
import csv
import json
import subprocess
import sys
from pathlib import Path

from reference_smoke import ASCEND, setup, workload


def run(plan, output):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from runner import idle
    if not idle(subprocess.check_output(["npu-smi", "info"], text=True, timeout=10)):
        raise RuntimeError("requires an idle dedicated 910B2C")
    import torch
    import torch_npu
    if (torch.npu.device_count() != 1 or torch.npu.get_device_name(0) != "Ascend910B2C"
            or torch_npu.__version__ != "2.10.0" or torch_npu.utils.get_cann_version(module="CANN") != "9.0.0"):
        raise RuntimeError("unexpected stack")
    entries, adts, entry_plan, instantiate, _ = setup(ASCEND, 8)
    from workloads.device import set_run_device
    from torch.utils._pytree import tree_map_only
    with output.open("x", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["op", "case", "draws", "status", "error"])
        for row in plan:
            op = row["op"]
            if op not in ("SamplingFromProbsFwdOp", "ChainSpeculativeSamplingFwdOp"):
                continue
            entry = entries[op]
            spec = entry["workloads"][row["row"]]
            call = instantiate(entry_plan(op, entry, adts, resolve=False), spec,
                               spec.get("dtype_cases", [{}])[row["variant"]])
            if row["source"] != ASCEND or call.case_id != row["case"]:
                raise ValueError("workload changed")
            torch.random.default_generator.manual_seed(75)
            ref = workload(op, entry["family"], call)
            args = ref.gen_inputs()
            rule = ref.verification(*args)

            def draw(*inputs):
                set_run_device("npu")
                try:
                    out = ref.ref_program(*(t.to("npu") for t in inputs))
                    torch.npu.synchronize()
                finally:
                    set_run_device("cpu")
                return tree_map_only(torch.Tensor, lambda t: t.cpu(), out)

            try:
                rule.probe(draw, args)
                status, error = "passed", ""
            except (RuntimeError, AssertionError, ValueError) as exc:
                status, error = "failed", type(exc).__name__
                print("DETAIL", str(exc)[:200])
            writer.writerow([op, call.case_id, 65536, status, error])
            f.flush()
            print(op, call.case_id, status, flush=True)


if __name__ == "__main__":
    run(json.loads(Path(sys.argv[1]).read_text()), Path(sys.argv[2]))
