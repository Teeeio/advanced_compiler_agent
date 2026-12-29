"""OpenTile 950PR development screen. Use only on a preflighted test instance."""
from hashlib import sha256
import json
import os
from pathlib import Path
import statistics
import sys

sys.path[:0] = [str(Path("base/src").resolve()), str(Path("base").resolve())]
import torch
import torch_npu
import tilelang
import triton
from benchmarks._cases.quantization import ENTRIES
from benchmarks.api import Case
from benchmarks.ascend.runner import benchmark_case, runtime_versions
from benchmarks.ascend.timing import FLUSH_BYTES, WARMUP, REPEATS
from tileops.manifest import load_adts, load_manifest, load_workloads
from tileops.manifest.plan import entry_plan
from tileops.manifest.workload import instantiate
from workloads.device import set_run_device
from timer import DevTimer
from fp8_group import FP8QuantFwdOp, MODES

assert __debug__ and torch.npu.device_count() == 1
set_run_device("npu")
torch.npu.set_device(0)
target = triton.runtime.driver.active.get_current_target()
assert target.backend == "opentile_ascend" and target.arch == torch.npu.get_device_name(0) == "Ascend950PR_9579"
assert (WARMUP, REPEATS, FLUSH_BYTES) == (3, 15, 1 << 30)
runner = "FP8QuantFwdOp"
opname = "FP8QuantPerTokenGroupFwdOp"
variant = os.environ["VARIANT"]
params = {"native": (4096, True, False), "div": (4096, False, False),
          "wide": (8192, True, False), "soft": (4096, True, True),
          **{name: (opts[0], not opts[3], False, name) for name, opts in MODES.items()}}[variant]
spec = json.loads(Path("cases.json").read_bytes())
entry = ENTRIES[runner]
plan = entry_plan(runner, load_manifest()[runner], load_adts(), resolve=False)
manifest = {}
for row in load_workloads(runner):
    for dtype in row["dtype_cases"]:
        call = instantiate(plan, row, dtype)
        manifest[call.case_id] = Case(call.case_id, call, entry)
assert len(spec) == 5 and manifest.keys() == spec.keys()
selected = list(spec)[:int(os.environ["COUNT"])]
env = dict(protocol="development-only-unlocked", acceptance=False, metric="mean_device_busy_union_ms",
           device=target.arch, backend=target.backend, cann=runtime_versions(torch_npu.utils.get_cann_version),
           python=sys.version, torch=torch.__version__, torch_npu=torch_npu.__version__,
           tilelang=tilelang.__version__, triton=triton.__version__, triton_file=triton.__file__,
           warmup=WARMUP, repeats=REPEATS, flush_bytes=FLUSH_BYTES, mbu_peak=1.6e12, mfu_peak=378.4704e12,
           source_sha256=sha256(Path("fp8_group.py").read_bytes()).hexdigest(), variant=variant,
           settings=params, selected=selected)
Path("environment.json").write_text(json.dumps(env, indent=2))


class Timer(DevTimer):
    def measure(self, fn, args, *, reset, name):
        kernel = op.compiled
        calls = 0

        def timed(*inputs):
            nonlocal calls
            output = fn(*inputs)
            assert op.compiled is kernel
            calls += 1
            return output

        data = self.sample(timed, args, reset=reset, name=name)
        assert calls == WARMUP + REPEATS and len(data["records"]) == REPEATS
        for record in data["records"]:
            assert record["profile_kernel_count"] == 1 and len(record["kernel_names"]) == 1
            assert kernel.name in record["kernel_names"][0], record
        return dict(**data, kernel_name=kernel.name, backend=target.backend)


proofs = {}
for phase in ("verify", "results"):
    timer = Timer(Path("profiles").resolve(), REPEATS) if phase == "results" else None
    scores = []
    with open(phase + ".jsonl", "x") as log:
        for cid in selected:
            expected, case = spec[cid], manifest[cid]
            assert expected["params"] == json.loads(json.dumps(case.params))
            seed = expected["seed"]
            assert seed == int.from_bytes(sha256(f"{runner}::{cid}".encode()).digest()[:4], "little")
            torch.manual_seed(seed)
            op = FP8QuantFwdOp(*params)
            impl = entry.binder(op, case)
            x, = case.inputs
            groups = x.numel() // x.shape[-1]
            size = x.numel() * (x.element_size() + 1) + 4 * groups
            assert size == expected["declared_bytes"] and 4*x.numel() + 2*groups == expected["flops"]
            print("START", phase, cid, variant)
            result = benchmark_case(case, {"opentile": impl}, timer, name=cid, verify_only=timer is None)["opentile"]
            corr = result["correctness"]
            assert corr["checked_outputs"] == corr["total_outputs"] == 2
            kernel = op.compiled
            assert kernel.metadata.target == target
            stages = {}
            for stage in ("ttir", "opentile", "opentileir", "npubin"):
                raw = kernel.asm[stage]
                if isinstance(raw, str):
                    raw = raw.encode()
                assert raw and raw != bytes(1)
                stages[stage] = sha256(raw).hexdigest()
                if not timer:
                    Path(f"{cid}.{stage}").write_bytes(raw)
            record = dict(op=opname, case_id=cid, seed=seed, params=case.params, status="verified",
                          outputs=expected["outputs"], correctness=corr, declared_bytes=size,
                          flops=expected["flops"], stage_sha256=stages, kernel_hash=kernel.hash)
            if timer:
                assert proofs[cid] == stages["npubin"]
                timing = result["measurement"]
                seconds = timing["latency_ms"] / 1000
                record.update(status="measured", mbu_pct=100 * size / env["mbu_peak"] / seconds,
                              mfu_pct=100 * expected["flops"] / env["mfu_peak"] / seconds, **timing)
                scores.append(record["mbu_pct"])
                print("MEASURED", cid, scores[-1], "MBU")
            else:
                proofs[cid] = stages["npubin"]
                print("CORRECT", cid, corr)
            print(json.dumps(record, allow_nan=False), file=log, flush=True)
            case._release()

summary = dict(cases=len(scores), windows=len(scores)*REPEATS, variant=variant, acceptance=False,
               mbu_pct=statistics.mean(scores) if len(scores)==5 else None)
Path("summary.json").write_text(json.dumps(summary, indent=2))
print("FP8_OPT_DONE", summary)
