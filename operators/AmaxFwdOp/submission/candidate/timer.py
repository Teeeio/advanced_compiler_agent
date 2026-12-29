import statistics, sys
from pathlib import Path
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
