"""Single backend for screening and full 950PR development measurements."""
import hashlib
import json
import statistics
import sys
from pathlib import Path

from operator_trial import measured_artifact

OP = "AmaxFwdOp"
ROOT = Path("base").resolve()
MBU_PEAK, MFU_PEAK = 1.6e12, 378.4704e12


def cases():
    from benchmarks._cases.reduction import ENTRIES
    from benchmarks.api import Case
    from tileops.manifest import load_adts, load_manifest, load_workloads
    from tileops.manifest.plan import entry_plan
    from tileops.manifest.workload import instantiate

    plan = entry_plan(OP, load_manifest()[OP], load_adts(), resolve=False)
    result = {}
    for row in load_workloads(OP):
        for dtype in row["dtype_cases"]:
            call = instantiate(plan, row, dtype)
            result[call.case_id] = Case(call.case_id, call, ENTRIES[OP])
    return result


class DevTimer:
    """Unlocked protocol. Keep the official flush, parser and one call per window."""

    def __init__(self, directory, repeats):
        import torch
        from benchmarks.ascend.timing import FLUSH_BYTES, FLUSH_NAME, _profile, _parse_ffts_profile
        from tilelang.profiler.msprof import get_msprof_cache_flush_kernel

        self.directory, self.repeats = directory, repeats
        self.buf = torch.empty(FLUSH_BYTES // 4, dtype=torch.int32, device="npu")
        self.flush = get_msprof_cache_flush_kernel(FLUSH_BYTES // 4, "int32")
        with _profile(directory / "flush-check") as prof:
            self.flush(self.buf)
            torch.npu.synchronize()
            prof.step()
        _parse_ffts_profile(Path(prof.prof_if.prof_path), 1, exclude_name_marker=FLUSH_NAME,
                            require_marker_seen=True)

    def measure(self, fn, args, *, reset, name):
        from tileops.kernels.ascend.reduction.amax import AscendAmaxKernel

        paths = []

        def trace(frame, event, arg):
            if event == "call" and frame.f_code is AscendAmaxKernel.forward.__code__:
                obj = frame.f_locals["self"]
                paths.append(getattr(obj, "variant", None) or ("torch.amax" if obj._library else "tree"))

        result = self.sample(fn, args, reset=reset, name=name, trace=trace)
        result["backend"], = paths
        return result

    def sample(self, fn, args, *, reset, name, trace=None):
        """Unscored windows. Only measure() binds an observed operator route."""
        import torch
        from benchmarks.ascend.profile_parser import _resolve_kernel_names
        from benchmarks.ascend.timing import FLUSH_NAME, WARMUP, _profile, _parse_ffts_profile

        records = []
        for i in range(-WARMUP, self.repeats):
            if reset:
                reset()
            self.flush(self.buf)
            torch.npu.synchronize()
            if i < 0:
                previous = sys.getprofile()
                if i == -1 and trace is not None:
                    sys.setprofile(trace)
                try:
                    result = fn(*args)
                finally:
                    sys.setprofile(previous)
                torch.npu.synchronize()
                del result
                continue
            with _profile(self.directory / name / f"repeat-{i:02d}") as prof:
                result = fn(*args)
                torch.npu.synchronize()
                prof.step()
            del result
            path = Path(prof.prof_if.prof_path)
            row = _parse_ffts_profile(path, 1, exclude_name_marker=FLUSH_NAME)
            if row["profile_excluded_kernel_count"] or row["profile_kernel_count"] <= 0 or row["latency_ms"] <= 0:
                raise RuntimeError("invalid device window")
            row["kernel_names"] = sorted(set(_resolve_kernel_names(path).values()))
            records.append(row)
        samples = [r["latency_ms"] for r in records]
        return dict(latency_ms=statistics.mean(samples), samples_ms=samples, records=records)


def check_edges(op, x, *, run=None):
    import torch

    # Place maxima in different planes, including the last non-contiguous plane.
    z = -torch.rand(tuple(x.shape), dtype=torch.float32).to(x.dtype)
    rows = z if x.ndim == 2 else z[-1]
    rows[:6, -1] = torch.tensor([float("nan"), -float("nan"), float("inf"),
                                 -0., 2., torch.finfo(x.dtype).max], dtype=x.dtype)
    reference = torch.amax(z, dim=op.dim)
    actual = (op if run is None else run)(z.npu())
    torch.testing.assert_close(actual.cpu(), reference, rtol=0, atol=0, equal_nan=True)


def setup(out, repeats, ids, selected):
    sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
    import torch
    import torch_npu
    import tilelang
    import tileops.ascend
    from benchmarks.ascend.runner import runtime_versions
    from benchmarks.ascend.timing import FLUSH_BYTES, WARMUP
    from tileops.backend import registry
    from tileops.kernels.ascend.reduction.amax import AscendAmaxKernel
    from workloads.device import set_run_device

    registry.ensure_loaded()
    if registry.LOAD_FAILURES:
        raise RuntimeError(registry.LOAD_FAILURES)
    set_run_device("npu")
    manifest = cases()
    if repeats == 15 and set(ids) != set(manifest):
        raise ValueError("incomplete full run")
    device = torch.npu.get_device_name(0)
    cann = runtime_versions(torch_npu.utils.get_cann_version)
    versions = (torch.__version__, torch_npu.__version__, tilelang.__version__)
    print(device, cann, versions, flush=True)
    if (torch.npu.device_count() != 1 or "950PR" not in device
            or versions != ("2.13.0+cpu", "2.13.0.rc1", "0.1.15")
            or any(v != ("25.7.rc1.10" if k == "DRIVER" else "9.2.0") for k, v in cann.items())):
        raise RuntimeError("unexpected platform")
    digest = hashlib.sha256()
    for folder in ("src/tileops", "benchmarks", "workloads"):
        for p in sorted((ROOT / folder).rglob("*")):
            if p.suffix in {".py", ".yaml"}:
                digest.update(p.relative_to(ROOT).as_posix().encode() + b"\0" + p.read_bytes())
    meta = dict(protocol="development-only-unlocked", metric="mean_device_busy_union_ms",
                warmup=WARMUP, repeats=repeats, flush_bytes=FLUSH_BYTES, mbu_peak=MBU_PEAK, mfu_peak=MFU_PEAK,
                device=device, python=sys.version, torch=versions[0], torch_npu=versions[1], tilelang=versions[2],
                cann=cann, source_sha256=digest.hexdigest(), selected=[(OP, cid) for cid in ids],
                script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                **measured_artifact(AscendAmaxKernel.forward, "trial.json" if selected else None, selected))
    (out / "environment.json").write_text(json.dumps(meta, indent=2))
    return manifest, DevTimer(out / "profiles", repeats)


def main(out, repeats, ids, selected):
    manifest, timer = setup(out, repeats, ids, selected)
    import torch
    from benchmarks._cases.reduction import ENTRIES
    from benchmarks.ascend.runner import benchmark_case
    from tileops.reduction import AmaxFwdOp

    with (out / "results.jsonl").open("x") as log:
        for cid in ids:
            case = manifest[cid]
            seed = int.from_bytes(hashlib.sha256(f"{OP}::{cid}".encode()).digest()[:4], "little")
            torch.manual_seed(seed)
            print("RUN", cid, flush=True)
            op = AmaxFwdOp(**case.arguments)
            impl = ENTRIES[OP].binder(op, case)
            result = benchmark_case(case, {"tileops": impl}, timer, name=f"{OP}/{cid}")["tileops"]
            m = result["measurement"]
            if m["backend"] not in ("torch.amax", "tree"):
                check_edges(op, case.inputs[0])
            flops, size = op.eval_roofline()
            seconds = m["latency_ms"] / 1000
            row = dict(op=OP, case_id=cid, params=case.params, seed=seed, status="measured",
                       flops=flops, declared_bytes=size, mbu_pct=100 * size / MBU_PEAK / seconds,
                       mfu_pct=100 * flops / MFU_PEAK / seconds, correctness=result["correctness"], **m)
            log.write(json.dumps(row, default=str) + "\n")
            log.flush()
            print(cid, m["backend"], f"{seconds*1e6:.3f} us MBU {row['mbu_pct']:.3f}%", flush=True)
            case._release()


if __name__ == "__main__":
    main(Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3].split(","), sys.argv[4:])
