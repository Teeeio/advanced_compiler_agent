"""Three sequential, anchor-only decisions. No per-shape results in the policy."""
import importlib
import json
from pathlib import Path
from statistics import median
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace


def direction(op, profile):
    counters = profile["counters"]
    if op == "ssd":
        return int(counters.get("aic_mac_ratio", 0) < 0.6)
    if op == "topp":
        return int(profile["tasks"] >= 16 and profile["longest_us"] < profile["sum_us"] / 2)
    load = max(counters.get("aiv_mte2_ratio", 0), counters.get("aiv_mte3_ratio", 0))
    return int(counters.get("aiv_vec_ratio", 0) > load)


def propose(op, spec, history):
    if not history:
        return spec["start"], "published-context"
    last = history[-1]
    if "error" in last:
        tried = {t["key"] for t in history}
        return next(k for k in [spec["reserve"], *spec["options"]] if k not in tried), "rejected"
    prof = last["profile"]
    index = direction(op, prof["candidate"])
    options = spec["options"]
    if len(history) == 1:
        return options[index], "pipeline"
    # A slowing challenger with no improvement in the longest task triggers a known alternative.
    tried = {t["key"] for t in history}
    if (spec["reserve"] not in tried and not last["advance"]
            and prof["candidate"]["longest_us"] >= prof["baseline"]["longest_us"]):
        return spec["reserve"], "restore"
    if options[index] in tried:
        return options[1-index], "other-axis"
    return options[index], "changed-pipeline"


def collect(plan, target):
    import torch
    import experiment as ex
    from runner import idle
    if not idle(subprocess.check_output(["npu-smi", "info"], text=True, timeout=10)):
        raise RuntimeError("expected idle device")
    ex.configure()
    result = json.loads(target.read_bytes()) if target.exists() else {}
    for op, spec in plan.items():
        history = result.setdefault(op, [])
        if len(history) == 3:
            continue
        case = spec["case"]
        mod = importlib.import_module(spec["module"])
        inputs, expected = mod.inputs(case, 521)
        args = ex.device_inputs(mod, inputs)

        def build(key):
            variant = importlib.import_module(spec["choices"][key])
            fn = variant.build(case, spec["variant"])
            if op != "ssd":
                return fn
            return lambda *xs: fn(*xs).contiguous()

        best = "base"
        for item in history:
            if item["advance"]:
                best = item["key"]
        current = build(best)
        ex.validate(mod, current, args, inputs, expected)
        while len(history) < 3:
            key, reason = propose(op, spec, history)
            start = time.monotonic()
            print("FEEDBACK", op, len(history)+1, key, reason, flush=True)
            item = dict(key=key, reason=reason, incumbent=best, advance=False)
            try:
                test = build(key)
                ex.validate(mod, test, args, inputs, expected)
                for fn in (current, test):
                    for _ in range(3):
                        fn(*args)
                torch.npu.synchronize()
                pair = [[], []]
                for side in (0, 1, 1, 0, 1, 0, 0, 1):
                    pair[side].append(ex.interval((current, test)[side], args, 1 if op == "topp" else 10))
                item["event"] = pair
                # Reuse the reviewed profiler only after Event timing has stopped.
                view = SimpleNamespace(inputs=mod.inputs, variants=lambda case: [best],
                                       build=lambda case, name: current if name == best else test)
                with tempfile.TemporaryDirectory() as temp:
                    profile = ex.profile_pair(view, case, key, Path(temp) / "trace")
                for p in profile.values():
                    p["counters"] = {k.strip().lower(): v for k, v in p["counters"].items()
                                     if k.strip().lower() in ("aic_mac_ratio", "aic_mte2_ratio",
                                                              "aiv_mte2_ratio", "aiv_mte3_ratio", "aiv_vec_ratio")}
                item["profile"] = profile
                if median(pair[1]) < median(pair[0]) and sum(y < x for x, y in zip(*pair)) >= 3:
                    item["advance"] = True
                    best, current = key, test
            except Exception as exc:
                print("DIAG_ERROR", op, key, str(exc)[:170], flush=True)
                item["error"] = type(exc).__name__
            item["seconds"] = round(time.monotonic() - start, 3)
            history.append(item)
            target.write_text(json.dumps(result, separators=(",", ":"), allow_nan=False), encoding="utf8")
            print("RECORDED", op, key, best, item["seconds"], flush=True)


if __name__ == "__main__":
    collect(json.loads(Path(sys.argv[1]).read_bytes()), Path(sys.argv[2]))
