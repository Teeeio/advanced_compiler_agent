"""Pack two immutable verification runners and test them in isolation on one idle 910B2C."""
import hashlib
import json
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

OLD = "cad3b16422fd37a560b141b17dd9a8a335be9506"
NEW = "bdbab5ab01dcba09e825edaf6f8b2edb934a2fee"
CASE = "linear-bias-fp32"

# Only the candidate is wrapped. Neither the seed nor the runner version is exposed to it.
PROBE = '''import ab_add
OP, CASES, inputs, check = ab_add.OP, ab_add.CASES, ab_add.inputs, ab_add.check
fault = "clean"

def variants(case):
    return ("tl_ub2048", "tl_ub4096")

def build(case, variant):
    kernel = ab_add.build(case, variant)
    if variant == "tl_ub2048" or fault in ("clean", "runner"):
        return kernel
    def candidate(x, y):
        z = kernel(x, y)
        hit = x[0, 2] > 0
        if fault == "input":
            x[0, 0].add_(hit.float())
        else:
            z[0, 0].add_(1.0 if fault == "early" else hit.float())
        return z
    return candidate
'''


def pack(path):
    def source(head, name):
        return subprocess.check_output(["git", "show", f"{head}:scripts/verification/{name}.py"])
    add = source(OLD, "study/add")
    assert add == source(NEW, "study/add")
    with zipfile.ZipFile(path, "x", zipfile.ZIP_DEFLATED) as archive:
        archive.write(__file__, "__main__.py")
        archive.writestr("sources/ab_old.py", source(OLD, "study/experiment"))
        archive.writestr("sources/ab_new.py", source(NEW, "study/experiment"))
        archive.writestr("sources/ab_add.py", add)
        archive.writestr("sources/ab_probe.py", PROBE)
        archive.writestr("sources/ab_runner.py", source(NEW, "runner"))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(out):
    import ab_old
    import ab_new
    import ab_probe as probe
    from ab_runner import idle
    if not idle(subprocess.check_output(["npu-smi", "info"], text=True, timeout=10)):
        raise RuntimeError("a single idle 910B2C is required")
    import torch
    device, environment = ab_new.configure()
    result = dict(device=device, environment=environment, case=CASE, old=OLD, new=NEW,
                  package=digest(sys.argv[0]), module=digest(probe.__file__), add=digest(probe.ab_add.__file__),
                  oracle=[], tests=[], timings=[])
    versions = {"old": ab_old, "new": ab_new}
    result["runners"] = {k: digest(v.__file__) for k, v in versions.items()}
    # Independently measure the number of wrong output/input elements for each test vector.
    for fault in ("clean", "early", "output", "input"):
        probe.fault = fault
        fn = probe.build(CASE, "tl_ub4096")
        for seed in (75, 193, 389):
            (x, y), expected = probe.inputs(CASE, seed)
            a, b = x.npu(), y.npu()
            got = fn(a, b).cpu()
            result["oracle"].append(dict(fault=fault, seed=seed, trigger=float(x[0, 2]),
                incorrect=int((got != expected).sum()), mutated=int((a.cpu() != x).sum() + (b.cpu() != y).sum())))

    def execute(version, fault):
        probe.fault = fault
        job = dict(id="isolated-ab", module="ab_probe", head=result[version], case=CASE, calls=10,
                   profile=False, sha256=result["module"], experiment_sha=(
                       "0"*64 if fault == "runner" else result["runners"][version]))
        if version == "new":
            job["repeat"] = True
        start = time.perf_counter()
        versions[version].run([job], target)
        elapsed = round((time.perf_counter() - start)*1000, 3)
        report = json.loads(target.read_bytes())
        assert (report["device"], report["environment"]) == (device, environment)
        row, = report["results"]
        return dict(version=version, fault=fault, ms=elapsed, cpu=row["cpu_check"],
                    stage=row["study"].get("stage", ""), error=row["error"],
                    audit=row["study"].get("audit"), baseline=row["baseline_samples"],
                    candidate=row["candidate_samples"])

    with tempfile.TemporaryDirectory() as folder:
        target = Path(folder) / "isolated.json"
        for fault in ("clean", "early", "output", "input", "runner"):
            for version in versions:
                result["tests"].append(execute(version, fault))
        # Exclude first compile. Time full clean run() calls, including CPU checks and local report I/O.
        for version in ("old", "new", "new", "old") * 3:
            result["timings"].append(execute(version, "clean"))
    with out.open("x", encoding="utf8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print("RESULT", digest(out))
    print("VERDICTS", [(r["fault"], r["version"], r["stage"] or r["cpu"]) for r in result["tests"]])


if __name__ == "__main__":
    if sys.argv[1] == "--pack":
        pack(Path(sys.argv[2]))
    else:
        with tempfile.TemporaryDirectory() as temp, zipfile.ZipFile(sys.argv[0]) as archive:
            for name in ("ab_old", "ab_new", "ab_probe", "ab_runner", "ab_add"):
                (Path(temp) / (name+".py")).write_bytes(archive.read("sources/"+name+".py"))
            sys.path.insert(0, temp)
            run(Path(sys.argv[1]))
