"""只读 Add 策略迁移实验。prepare snapshot.json plan.json；run plan.json result.json。

两组使用同一内核模板和三个候选预算。留出规模不属于已有交付用例，
只测已发布分块向新形状扩展的收益。第三份输入只比较已锁定的两个选择。
"""
import argparse
import hashlib
import json
from math import prod
from pathlib import Path
import re
from statistics import median
import subprocess

if __package__:
    from . import add, add_cast, add_guided, experiment
else:
    import add
    import add_cast
    import add_guided
    import experiment


HOLDOUTS = ((1536, 4096), (768, 11008))
TYPES = ("float16", "bfloat16", "float32")
DEVICE = "Ascend910B2C"
CALLS = 10


def schedule(sources):
    """只读已冻结的来源和搜索空间。首轮原顺序由 add / add_cast 的分块表决定。"""
    cases = []
    for shape in HOLDOUTS:
        for dtype in TYPES:
            source = add_cast if dtype == "bfloat16" else add
            blind = list(source._BLOCKS.values())
            width = source._BLOCKS[sources[dtype]["selected"]]
            guided = [blind[0], width, width * 2]
            if len(set(guided)) != len(blind) or any(prod(shape) % (2 * w) for w in blind + guided):
                raise ValueError("invalid candidate budget or incomplete tile")
            name = f"holdout-{shape[0]}x{shape[1]}-{dtype}"
            # 每个形状使用独立的新随机流。两组共享同一组造数种子，先后顺序交替。
            i = len(cases)
            cases.append(dict(case=name, shape=list(shape), dtype=dtype, blind=blind, guided=guided,
                              seeds=[75001 + i, 193001 + i, 389001 + i],
                              order=["blind", "guided"] if i % 2 == 0 else ["guided", "blind"]))
    return dict(protocol="add-guide-holdout-v1", device=DEVICE, calls=CALLS, sources=sources, cases=cases)


def prepare(snapshot):
    """只采纳早期 Add 试验中发布的结构化事实，不将作者、自由文本或环境信息打入计划。"""
    jobs = {j["id"]: j for j in snapshot["jobs"] if j["op"] == add.OP}
    facts = {f["id"]: f for f in snapshot["facts"] if f["op"] == add.OP and f["pr"] in (7, 8)}
    if any(prod(cfg["shape"]) == prod(s) for cfg in add.CASES.values() for s in HOLDOUTS):
        raise ValueError("holdout already in Add workloads")
    choices = add_guided.proposals(facts.values(), jobs)
    sources = {}
    for dtype in TYPES:
        module, pr = (add_cast, 8) if dtype == "bfloat16" else (add, 7)
        module_name = Path(module.__file__).stem
        digest = hashlib.sha256(Path(module.__file__).read_text(encoding="utf-8").encode()).hexdigest()
        group = sorted(name for name, cfg in add_guided.CASES.items() if cfg["dtype"] == dtype)
        if len(group) != 2 or not all(name in choices for name in group):
            raise ValueError(f"missing published strategy for {dtype}")
        strategies = [facts[choices[name]["strategy"]] for name in group]
        ids = sorted(f["run_id"] for f in strategies)
        head = strategies[0]["head"]
        selected = jobs[ids[0]]["study"]["selected"]
        for f in strategies:
            name = f["case"]
            key = f"pr{pr}-{head}-{module_name}-{name}-rank75-check193-abba-v1"
            job = jobs[f["run_id"]]
            measurement = facts.get("measurement-" + key, {})
            if (not re.fullmatch("[0-9a-f]{40}", head) or f["run_id"] != key
                    or f["id"] != "strategy-" + key or sorted(f["evidence"]) != ids
                    or f["pr"] != pr or job["pr"] != pr or job["module"] != module_name
                    or job["sha256"] != digest or job["cpu_check"] != "passed"
                    or job["kb_status"] != "published" or job["fact_id"] != "measurement-" + key
                    or measurement.get("kind") != "measurement"
                    or any(measurement.get(k) != f[k] for k in ("status", "head", "run_id", "case", "device", "pr"))):
                raise ValueError("unpublished or mismatched Add evidence")
            info = job["study"]
            base = info["baseline"]
            a, b = job["baseline_samples"], job["candidate_samples"]
            ranks = info["rank_us"]
            if (info["selected"] != selected or info["candidate"] != selected
                    or module._BLOCKS[base] != 2048 or job["calls"] != CALLS
                    or len(a) != 6 or len(b) != 6 or not all(0 < y < x < 1e9 for x, y in zip(a, b))
                    or len(ranks[base]) != 3 or len(ranks[selected]) != 3
                    or not 0 < median(ranks[selected]) < median(ranks[base])):
                raise ValueError("source samples do not support the published selection")
        sources[dtype] = dict(selected=selected, sha256=digest,
                              strategies=["strategy-" + key for key in ids],
                              measurements=["measurement-" + key for key in ids])
    plan = schedule(sources)
    if any(case["case"] == j["case"] for case in plan["cases"] for j in jobs.values()):
        raise ValueError("holdout already measured")
    return plan


def compile_add(shape, dtype, width):
    """将 add_guided 的展平内核用于两组全部宽度，避免同时改变地址计算。"""
    global tl, T
    import tilelang as tl
    import tilelang.language as T

    @tl.jit(out_idx=[-1])
    def flat(rows, block, kind):
        @T.prim_func
        def main(A: T.Tensor((rows, block), kind), B: T.Tensor((rows, block), kind),
                 C: T.Tensor((rows, block), kind)):
            with T.Kernel(rows // 2, is_npu=True) as (pid, vid):
                r = pid * 2 + vid
                x = T.alloc_ub((1, block), kind)
                y = T.alloc_ub((1, block), kind)
                z = T.alloc_ub((1, block), kind)
                with T.Scope("V"):
                    T.copy(A[r, 0], x)
                    T.copy(B[r, 0], y)
                    T.barrier_all()
                    if kind == "bfloat16":
                        a = T.alloc_ub((1, block), "float32")
                        b = T.alloc_ub((1, block), "float32")
                        c = T.alloc_ub((1, block), "float32")
                        T.tile.cast(a, x, "CAST_NONE", block)
                        T.tile.cast(b, y, "CAST_NONE", block)
                        T.barrier_all()
                        T.tile.add(c, a, b)
                        T.barrier_all()
                        T.tile.cast(z, c, "CAST_RINT", block)
                    else:
                        T.tile.add(z, x, y)
                    T.barrier_all()
                    T.copy(z, C[r, 0])
        return main

    rows = prod(shape) // width
    kernel = flat(rows, width, dtype)
    return lambda x, y: kernel(x.view(rows, width), y.view(rows, width)).view_as(x)


def device_probe(case):
    """每个形状独立编译缓存；两组的有效性检查、预热和计时各自独立。"""
    import torch

    kernels = {}

    def probe(width, seed, record):
        record["stage"] = "compile"
        if width not in kernels:
            kernels[width] = compile_add(case["shape"], case["dtype"], width)
        fn = kernels[width]
        record["stage"] = "validate"
        rng = torch.Generator(device="cpu").manual_seed(seed)
        inputs = tuple(torch.randn(case["shape"], dtype=getattr(torch, case["dtype"]),
                                   device="cpu", generator=rng) for _ in range(2))
        args = tuple(x.npu() for x in inputs)
        experiment.validate(add, fn, args, inputs, torch.add(*inputs))
        record["stage"] = "warmup"
        for _ in range(3):
            fn(*args)
        torch.npu.synchronize()
        record["stage"] = "time"
        return lambda: experiment.interval(fn, args, CALLS)

    return probe


def paired(record, a, b):
    record["samples_us"] = [[], []]
    for _ in range(3):
        for side in (0, 1, 1, 0):
            record["samples_us"][side].append((a, b)[side]())
    return record["samples_us"]


def search(widths, seeds, probe):
    """初筛失败消耗一个名额；不借用另一组结果，也不替补失效候选。"""
    baseline = widths[0]
    trials, timers = {}, {}
    row = dict(trials=[], selected=None, status="failed")
    for width in widths:
        trial = dict(width=width, rank_us=[])
        row["trials"].append(trial)
        trials[width] = trial
        try:
            timers[width] = probe(width, seeds[0], trial)
        except Exception as e:
            trial["error"] = type(e).__name__
    for order in (widths, widths[::-1], widths):
        for width in order:
            if width in timers:
                try:
                    trials[width]["rank_us"].append(timers[width]())
                except Exception as e:
                    trials[width]["error"] = type(e).__name__
                    del timers[width]
    if baseline not in timers:
        return dict(row, reason="baseline_failed")
    alternatives = [w for w in widths[1:] if w in timers]
    rank = {w: median(trials[w]["rank_us"]) for w in timers}
    timers.clear()
    recheck = row["recheck"] = {}
    try:
        recheck["width"] = baseline
        base = probe(baseline, seeds[1], recheck)
        row.update(selected=baseline, status="fallback", reason="no_valid_candidate")
        if not alternatives:
            return row
        winner = row["candidate"] = min(alternatives, key=rank.get)
        recheck["width"] = winner
        other = probe(winner, seeds[1], recheck)
        a, b = paired(recheck, base, other)
        if rank[winner] < rank[baseline] and all(y < x for x, y in zip(a, b)):
            row.update(selected=winner, status="adopted", reason="rank_and_six_pairs")
        else:
            row["reason"] = "rank_or_pairs_not_unanimous"
    except Exception as e:
        recheck["error"] = type(e).__name__
        row["reason"] = "recheck_failed"
    return row


def compare(case, probe):
    result = dict(case=case["case"], outcome="failed")
    first, second = case["order"]
    for arm in (first, second):
        result[arm] = search(case[arm], case["seeds"][:2], probe)
    if any(result[arm]["selected"] is None for arm in (first, second)):
        return result
    final = result["holdout"] = dict(order=[first, second])
    try:
        timers = []
        for arm in (first, second):
            final["arm"] = arm
            timers.append(probe(result[arm]["selected"], case["seeds"][2], final))
        final.pop("arm")
        samples = dict(zip((first, second), paired(final, *timers)))
    except Exception as e:
        final["error"] = type(e).__name__
        return result
    blind, guided = samples["blind"], samples["guided"]
    same = result["blind"]["selected"] == result["guided"]["selected"]
    result["speedup"] = 1. if same else median(blind) / median(guided)
    if same:
        result["outcome"] = "same_choice"
    elif all(y < x for x, y in zip(blind, guided)):
        result["outcome"] = "guided_faster"
    elif all(x < y for x, y in zip(blind, guided)):
        result["outcome"] = "blind_faster"
    else:
        result["outcome"] = "inconclusive"
    return result


def run(plan, target):
    from runner import idle

    if plan != schedule(plan["sources"]):
        raise ValueError("unexpected plan or holdout protocol")
    if not idle(subprocess.check_output(["npu-smi", "info"], text=True, timeout=10)):
        raise RuntimeError("requires an idle dedicated 910B2C")
    device, env = experiment.configure()
    env = " ".join(t for t in env.split() if not t.startswith(("rank=", "check=")))
    report = dict(plan=plan, device=device, environment=env, results=[],
                  script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    for case in plan["cases"]:
        result = compare(case, device_probe(case))
        report["results"].append(result)
        target.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        print(case["case"], result["outcome"], result.get("speedup"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run"))
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    data = json.loads(args.source.read_text(encoding="utf-8-sig"))
    if args.target.exists():
        raise FileExistsError("use a new output path")
    if args.action == "prepare":
        args.target.write_text(json.dumps(prepare(data), indent=2), encoding="utf-8")
    else:
        run(data, args.target)
