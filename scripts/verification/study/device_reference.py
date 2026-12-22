"""Single-seed reference portability on a dedicated Linux 910B2C, never a performance result."""
import csv
import gc
import json
import signal
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

from reference_smoke import ASCEND, GPU, MIB, setup, workload

FIELDS = "op source case ledger size seed status stage reason kind checked total max_abs seconds".split()


def evaluate(row, config, result):
    import torch
    from workloads.device import set_run_device
    from workloads.numerics import compare_outputs
    from torch.utils._pytree import tree_map_only, tree_leaves

    entries, adts, entry_plan, instantiate, _ = config
    op = row["op"]
    entry = entries[op]
    spec = entry["workloads"][row["row"]]
    call = instantiate(entry_plan(op, entry, adts, resolve=False), spec,
                       spec.get("dtype_cases", [{}])[row["variant"]])
    if call.case_id != row["case"]:
        raise ValueError("workload changed")
    torch.random.default_generator.manual_seed(75)
    ref = workload(op, entry["family"], call)
    result["stage"] = "inputs"
    args = ref.gen_inputs()
    rule = ref.verification(*args)
    result["kind"] = rule.kind
    result["stage"] = "transfer"

    def upload(t):
        moved = t.to("npu")
        if moved.dtype != t.dtype:
            raise TypeError("input dtype converted")
        return moved

    device_args = tree_map_only(torch.Tensor, upload, args)
    result["stage"] = "npu_reference"
    set_run_device("npu")
    # NSAFwdCall stores the all-ones gate on the workload, outside gen_inputs().
    device_ref = workload(op, entry["family"], call) if op == "NSAVarlenFwdOp" else ref
    out = device_ref.ref_program(*device_args)
    torch.npu.synchronize()
    tensors = [t for t in tree_leaves(out) if isinstance(t, torch.Tensor)]
    if not tensors or any(t.device.type != "npu" for t in tensors):
        result.update(status="unchecked", reason="non_npu_output")
        return
    actual = tree_map_only(torch.Tensor, lambda t: t.detach().cpu(), out)
    del out, tensors, device_args
    result["stage"] = "cpu_reference"
    set_run_device("cpu")
    expected = ref.ref_program(*args)
    result["stage"] = "compare"
    check = compare_outputs(actual, expected, rule)
    status = "matched" if check.checked_outputs and not check.unchecked_reason else "unchecked"
    result.update(status=status, checked=check.checked_outputs, total=check.total_outputs,
                  max_abs=check.max_abs_err)


def worker(tree, plan):
    import torch
    import torch_npu
    if torch.npu.device_count() != 1 or torch.npu.get_device_name(0) != "Ascend910B2C":
        raise RuntimeError("unexpected device")
    cann = torch_npu.utils.get_cann_version(module="CANN")
    print("ENV", tree, torch.npu.get_device_name(0), torch.__version__, torch_npu.__version__, cann)
    if torch.__version__.split("+")[0] != "2.10.0" or torch_npu.__version__ != "2.10.0" or cann != "9.0.0":
        raise RuntimeError("unexpected stack")
    config = setup(tree, 8)
    from workloads.device import set_run_device
    for idx, row in plan:
        print("RUN", idx, row["op"], row["case"], flush=True)
        signal.alarm(720 if row["op"].startswith("MLAVarlen") else
                     480 if row["op"] in ("DSADenseFwdOp", "MLADenseBwdOp") else
                     240 if row["size"] > 6 * 1024 * MIB else 100)
        result = dict(stage="load")
        try:
            evaluate(row, config, result)
        except Exception as exc:
            mismatch = isinstance(exc, AssertionError) and result["stage"] == "compare"
            result.update(status="mismatch" if mismatch else "error", reason=type(exc).__name__)
            print("DETAIL", idx, str(exc).replace("\n", " ")[:240], flush=True)
        finally:
            set_run_device("cpu")
            signal.alarm(0)
        print("DONE", json.dumps(result, allow_nan=False), flush=True)
        if row["size"] > 256 * MIB:
            gc.collect()
            torch.npu.empty_cache()


def scan(rows, output, extended=False):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from runner import idle
    if not idle(subprocess.check_output(["npu-smi", "info"], text=True)):
        raise RuntimeError("need one healthy idle 910B2C")
    if extended:
        available = int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0])
        if available < 48 * 1024**2:
            raise RuntimeError("large reference rechecks require 48 GiB available host memory")
    counts = Counter()
    with output.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()

        def save(i, **values):
            r = rows[i]
            writer.writerow(dict({k: r[k] for k in FIELDS[:5]}, seed=75, **values))
            f.flush()
            counts[values["status"]] += 1
            print("RESULT", sum(counts.values()), i, r["op"], values["status"], values["stage"], flush=True)

        seen = set()
        groups = {}
        for i, r in enumerate(rows):
            op = r["op"]
            if extended:
                limit = {"MoEExpertMLPFwdOp": 8, "MoEGroupedGemmFwdOp": 8, "FusedMoESharedExpertFwdOp": 8,
                         "MLAVarlenBwdOp": 11, "MLADenseBwdOp": 6, "DSADenseFwdOp": 6}
                if r["size"] > limit[op] * 1024 * MIB:
                    raise ValueError("case outside reviewed memory range")
                # Release all host and device allocations between high-memory cases.
                groups[i, r["source"]] = [(i, r)]
                continue
            if op in ("DeltaNetFwdOp", "GLAFwdOp") or r["size"] > 6 * 1024 * MIB:
                save(i, status="skipped", stage="plan", reason="needs_fla" if op in
                     ("DeltaNetFwdOp", "GLAFwdOp") else "spec_gt_6GiB")
                continue
            group = 0 if op not in seen else 1 if r["size"] <= 256 * MIB else 2
            if op.startswith("MLAVarlen"):
                group += 3
            seen.add(op)
            groups.setdefault((group, r["source"]), []).append((i, r))
        for (_, tree), batch in sorted(groups.items()):
            while batch:
                with subprocess.Popen([sys.executable, "-Bu", __file__, tree], text=True,
                                      stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
                    json.dump(batch, proc.stdin)
                    proc.stdin.close()
                    active = None
                    for line in proc.stdout:
                        if line.startswith("RUN "):
                            active = int(line.split()[1])
                            start = time.monotonic()
                            print(line.strip(), flush=True)
                        elif line.startswith("DONE "):
                            assert batch[0][0] == active
                            save(active, **json.loads(line[5:]), seconds=round(time.monotonic() - start, 3))
                            batch.pop(0)
                            active = None
                        else:
                            print(line.strip(), flush=True)
                if active is not None:
                    save(active, status="timeout" if proc.returncode == -signal.SIGALRM else "interrupted",
                         stage="worker", reason=str(proc.returncode))
                    batch.pop(0)
                elif proc.returncode or batch:
                    raise RuntimeError(f"worker exited {proc.returncode} outside a case")
    print("TOTAL", counts)


if __name__ == "__main__":
    if sys.argv[1] in (ASCEND, GPU):
        worker(sys.argv[1], json.load(sys.stdin))
    else:
        scan(json.loads(Path(sys.argv[1]).read_text()), Path(sys.argv[2]), sys.argv[3:] == ["--extended"])
