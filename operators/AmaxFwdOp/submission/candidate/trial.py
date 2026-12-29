"""AmaxFwdOp single-card development timing after the original precision suite."""
import hashlib
import json
from pathlib import Path
import runpy
import statistics
import sys

assert __debug__
spec = json.loads(Path("identity.json").read_bytes())
checks = Path("precision")
checks.mkdir()
sys.argv = ["verify.py", str(checks)]
runpy.run_path("verify.py", run_name="__main__")
precision = [json.loads(s) for s in (checks / "results.jsonl").read_bytes().splitlines()]
assert len(precision) == 5 and all(p["status"] == "precision_pass" for p in precision)

sys.path[:0] = [str(Path("base/src").resolve()), str(Path("base").resolve())]
import torch
import torch_npu
import tilelang
from amax import AmaxFwdOp
from manifest import cases
from benchmarks._cases.reduction import ENTRIES
from benchmarks.ascend.runner import benchmark_case, runtime_versions
from benchmarks.ascend.timing import FLUSH_BYTES, WARMUP, REPEATS
from workloads.device import set_run_device
from timer import DevTimer

set_run_device("npu")
opname = "AmaxFwdOp"
manifest = cases()
assert sorted(manifest) == sorted(spec["cases"]) == sorted(p["case_id"] for p in precision)
env = json.loads((checks / "environment.json").read_bytes())
env.update(protocol="development-only-unlocked", acceptance=False, metric="mean_device_busy_union_ms",
           warmup=WARMUP, repeats=REPEATS, flush_bytes=FLUSH_BYTES, mbu_peak=1.6e12, mfu_peak=378.4704e12,
           tilelang=tilelang.__version__, cann=runtime_versions(torch_npu.utils.get_cann_version),
           source_sha256=hashlib.sha256(Path("amax.py").read_bytes()).hexdigest(),
           team=spec["team"], upstream=spec["upstream"])
assert (WARMUP, REPEATS, FLUSH_BYTES) == (3, 15, 1 << 30)
assert env["device"] == env["arch"] == "Ascend950PR_9579" and env["backend"] == "opentile_ascend"
assert env["source_sha256"] == spec["source_sha256"]
Path("environment.json").write_text(json.dumps(env, indent=2))


class Timer(DevTimer):
    def measure(self, fn, args, *, reset, name):
        kernel = op.compiled
        assert kernel.hash == proof["checks"][0]["kernel_hash"]
        assert hashlib.sha256(kernel.asm["npubin"]).hexdigest() == proof["stage_sha256"]["npubin"]
        calls = 0

        def timed(*inputs):
            nonlocal calls
            result = fn(*inputs)
            assert op.compiled is kernel
            calls += 1
            return result

        data = self.sample(timed, args, reset=reset, name=name)
        assert calls == WARMUP + REPEATS and len(data["records"]) == REPEATS
        for record in data["records"]:
            assert record["profile_kernel_count"] == 1 and len(record["kernel_names"]) == 1, record
            assert kernel.name in record["kernel_names"][0], (kernel.name, record)
        return dict(**data, kernel_name=kernel.name, kernel_hash=kernel.hash,
                    backend=kernel.metadata.target.backend, npubin_sha256=proof["stage_sha256"]["npubin"])


timer = Timer(Path("profiles").resolve(), REPEATS)
scores = []
with open("results.jsonl", "x") as log:
    for proof in precision:
        cid = proof["case_id"]
        case, expected = manifest[cid], spec["cases"][cid]
        assert json.loads(json.dumps(case.params)) == expected["params"] == proof["params"]
        torch.manual_seed(proof["seed"])
        op = AmaxFwdOp(**case.arguments)
        impl = ENTRIES[opname].binder(op, case)
        x, = case.inputs
        flops = x.numel()
        size = (flops + x.shape[-2]) * x.element_size()
        assert (flops, size) == (expected["flops"], expected["declared_bytes"])
        print("START measure", cid)
        result = benchmark_case(case, {"opentile": impl}, timer, name=cid)["opentile"]
        corr, m = result["correctness"], result["measurement"]
        assert corr["checked_outputs"] == corr["total_outputs"] == 1 and corr["max_abs_err"] == 0
        seconds = m["latency_ms"] / 1000
        row = dict(op=opname, case_id=cid, seed=proof["seed"], params=case.params, status="measured",
                   outputs=expected["outputs"], correctness=corr, flops=flops, declared_bytes=size,
                   mbu_pct=100 * size / env["mbu_peak"] / seconds,
                   mfu_pct=100 * flops / env["mfu_peak"] / seconds, **m)
        print(json.dumps(row, allow_nan=False), file=log, flush=True)
        print(cid, "MBU", row["mbu_pct"], "latency_us", seconds * 1e6)
        scores.append(row["mbu_pct"])
        case._release()

summary = dict(cases=len(scores), windows=len(scores)*REPEATS, mbu_pct=statistics.mean(scores),
               target_pct=spec["target"], acceptance=False)
Path("summary.json").write_text(json.dumps(summary, allow_nan=False, indent=2))
print("AMAX_DEV_MEASURED", summary)
