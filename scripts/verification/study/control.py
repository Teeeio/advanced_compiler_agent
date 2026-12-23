"""Review-pinned studies. Only the installed, digest-verified modules can run."""
import hashlib
import importlib
import json
import math
import re
from pathlib import Path
from statistics import median

from runner import compatible_versions

HERE = Path(__file__).resolve().parent
PROTOCOL = "rank75-check193-abba-v1"
DEVICE = "Ascend910B2C"
PROFILE = {"add": "hidden-state-prefill-fp32", "amax": "long-seq-bfloat16",
           "rms": "llama-8b-decode-bfloat16", "minp": "llama-8b-b64-bfloat16", "topp": "llama-8b-b1-bf16"}
EXTRA = {"rms_writeback": "llama-8b-prefill-bfloat16", "rms_transfer": "llama-405b-prefill-bfloat16",
         "add_cast": "hidden-state-prefill-bf16", "topp_fix": "llama-8b-b1-bf16",
         "topp_stable": "llama-8b-b1-fp32", "ssd": "mamba2-780m-float16",
         "hadamard": "llama-8b-decode-bfloat16", "add_guided": "hidden-state-prefill-fp32",
         "merge": "qwen3-235b-dcp-bfloat16", "topk": "llama-8b-b1-bfloat16",
         "add_channel": "cnn-feat-broadcast-fp32", "topp_tile": "llama-8b-b1-fp32",
         "amax_tile": "hidden-state-bfloat16", "gemm": "ds-v3-decode-down-bfloat16",
         "conv_update": "mamba2-2.7b-decode-b64-bfloat16", "recurrent": "mamba2-1p3b-bfloat16",
         "topktopp": "llama-8b-b1-float32", "mhc_post": "hidden-1920",
         "postpermute": "ds-v3-ep8-t100-bfloat16",
         "rms_tile": "llama-8b-prefill-bfloat16", "minp_tile": "llama-8b-b64-bfloat16",
         "state_passing": "1p3b-init-fp16", "coupling": "mamba2-780m-float16",
         "rms_native": "llama-8b-prefill-bfloat16", "mhc_post_native": "hidden-1920",
         "state_passing_native": "1p3b-init-bf16", "kv_mla": "ds-v3-prefill-bfloat16-bfloat16",
         "kv_gather": "llama-cp-unaligned-bf16", "kv_write": "llama-8b-prefill-bfloat16",
         "moe_pre": "ds-v3-ep8-t100-bfloat16", "moe_align": "ds-v3-t512-int32",
         "moe_topk": "ds-v3-grouped-t64-float16", "moe_shared": "32x5120x1536-bfloat16",
         "state_passing_fix": "1p3b-init-fp16", "recurrent_native": "mamba2-1p3b-bfloat16",
         "moe_topk_tile": "kimi-k2-t512-bias-bfloat16", "merge_tile": "qwen3-235b-dcp-bfloat16",
         "hadamard_tile": "llama-8b-decode-bfloat16", "conv2d": "resnet-3x3-bias-bfloat16",
         "mhc_pre": "hidden-1920", "causal_conv": "mamba2-2.7b-prefill-4k-bf16",
         "engram_conv": "train-s96-bfloat16", "delta_recurrent": "serving-b1-h32-bfloat16",
         "gla_recurrent": "serving-b1-h32", "gdn_decode": "q35-gva-decode-b1-float16",
         "gqa_dense": "qwen3-30b-1k-float16", "gqa_lse": "llama-8b-short-bf16",
         "chunk_state_tile": "mamba2-780m-float16-float32",
         "ssd_native": "mamba2-780m-float16", "rope_history": "llama3-8b-decode-b64-bfloat16",
         "engram_decode": "serving-b8-bfloat16", "engram_bwd": "train-s96-bfloat16 #2",
         "mha_decode": "speculative-decode-fp16", "mla_decode": "ds-v3-single-request-bfloat16",
         "fft_c2c": "latency-4k-complex64", "chunk_scan": "780m-fp16",
         "mamba2": "mamba2-2p7b-bfloat16", "moe_grouped": "qwen3-30b-ep8-routed256-bfloat16",
         "mla_paged": "ds-v3-ragged-bfloat16-bfloat16", "gqa_paged": "llama-70b-p64-float16-float16",
         "moe_indexed": "qwen3-235b-t32-bfloat16", "gla_chunk": "2k-fp16",
         "gqa_dense_bwd": "llama-8b-short-float16", "gqa_varlen": "llama-8b-uniform-float16",
         "moe_expert": "gpt-oss-20b-prefill-bf16", "moe_fused_experts": "gpt-oss-20b-prefill-bfloat16",
         "moe_fused": "qwen3-30b-decode-b1-bfloat16", "select_window": "ds-v32-topk-decode-b1",
         "kda_forward": "kda-tp1-decode-b1-bfloat16", "nsa_forward": "prefill-ragged-bfloat16",
         "nsa_compressed": "prefill-ragged-bfloat16", "gqa_bwd": "llama-70b-short-bfloat16",
         "mla_dense_bwd": "ds-v2-lite-3k-bfloat16", "gla_chunk_bwd": "train-2k-float16",
         "delta_chunk_bwd": "train-2k-fp16", "selective_scan": "mamba-2.8b-decode-bfloat16",
         "dsa_dense": "ds-v32-kv4k-bfloat16", "nsa_topk": "prefill-4x1k-float16",
         "lightning_index": "short-prefill-bfloat16", "sampling_chain": "llama-8b-b16-n4-float32",
         "mla_varlen": "kimi-k2-4x8k-bfloat16",
         "gqa_bwd_long": "llama-70b-long-bfloat16", "gqa_dense_bwd_long": "llama-8b-long-float16",
         "mla_decode_large": "mla-b128-4096-bfloat16", "mla_paged_long": "ds-v3-32k-bfloat16-bfloat16",
         "gqa_paged_long": "llama-8b-32k-p64-float16-float16", "delta_chunk_forward": "train-2k-float16",
         "gqa_varlen_more": "llama-8b-rope-partial-float16", "gdn_long": "q35-397b-tp8-2048-float16",
         "mla_dense_bwd_long": "ds-v3-4k-bfloat16",
         "moe_expert_more": "qwen3-235b-decode-fp16", "moe_fused_experts_more": "qwen3-235b-decode-float16",
         "moe_fused_more": "qwen3-30b-decode-b32-bfloat16", "kda_long": "kda-tp8-4096-bfloat16",
         "kda_long_packed": "kda-tp8-1024-7168-bfloat16", "kda_long_large": "kda-tp4-65536-bfloat16",
         "kda_long_xl": None, "dsa_long_a": "mla-d512-h64-kv8k-bfloat16",
         "dsa_long_b": "mla-d512-h128-kv8k-bfloat16", "dsa_long_c": None,
         "dsa_long_d": None, "dsa_long_e": None, "dsa_long_f": None, "mla_varlen_bwd": None,
         "moe_shared_large": "glm45-t32-bfloat16", "moe_grouped_large": "ds-v3-decode-down-bfloat16-float32",
         "moe_shared_qwen": "qwen3-235b-t512-bfloat16", "moe_grouped_up": "ds-v3-decode-swiglu-bfloat16",
         "moe_indexed_xl": None, "moe_expert_xl": None, "moe_fused_experts_xl": None,
         "moe_routed_xl": None, "moe_routed_shared_xl": None, "moe_kimi_shared_xl": None,
         "dsa_paged": "ds-v32-tp2-1k", "quant_fp8": "kv-index-context-chunk-float16",
         "kv_gather_fp8": "mla-chunk-fp8-fp16", "kv_write_fp8": "qwen3-235b-fp8-bfloat16-float8_e4m3fn",
         "kv_mla_fp8": "ds-v3-fp8-rope-bfloat16-float8_e4m3fn-float32",
         "gqa_dense_fp8": "prefill-scaled-float8_e4m3fn", "gqa_varlen_fp8": "llama-8b-fp8-float8_e4m3fn",
         "gqa_paged_fp8": "llama-8b-fp8kv-decode-float16-float8_e4m3fn",
         "mla_paged_fp8": "kimi-k2-fp8-bfloat16-float8_e4m3fn", "moe_grouped_fp8": "qwen3-235b-dec-b64-down",
         "lightning_index_fp8": "ds-v32-decode-b1-float8_e4m3fn", "sampling_probs": "b64",
         "fft_double": "throughput-4k-complex128",
         "gla_verified": "decode-b1-d64-bfloat16", "delta_verified": "prefill-2k-bfloat16",
         "moe_up_recheck": "ds-v3-decode-mlp-up-bfloat16"}

# A full 4096-query DSA reference or large MoE weights can take minutes per seed.
# Split before claiming the device. Keep the original 30-minute lease for each group.
LONG_GROUPS = (
    ("mla_dense_bwd_long",), ("kda_long", "kda_long_packed"),
    ("moe_expert_more", "moe_fused_experts_more", "moe_fused_more"),
    ("dsa_long_a", "dsa_long_b"), ("kda_long_large",), ("dsa_long_c", "dsa_long_d"),
    ("kda_long_xl",), ("dsa_long_e",), ("dsa_long_f",),
    ("moe_shared_large", "moe_grouped_large"), ("mla_varlen_bwd",),
    ("moe_shared_qwen",), ("moe_grouped_up",), ("moe_indexed_xl",), ("moe_expert_xl",),
    ("moe_fused_experts_xl",), ("moe_routed_xl",), ("moe_routed_shared_xl",), ("moe_kimi_shared_xl",),
    ("dsa_paged", "quant_fp8", "kv_gather_fp8", "kv_write_fp8", "kv_mla_fp8"),
    ("gqa_dense_fp8", "gqa_varlen_fp8", "gqa_paged_fp8", "mla_paged_fp8"),
    ("moe_grouped_fp8",), ("lightning_index_fp8",), ("sampling_probs",),
    ("fft_double",), ("gla_verified",), ("delta_verified",), ("moe_up_recheck",),
)
LONG_GROUP = {name: group for group in LONG_GROUPS for name in group}
LEASE_LIMIT = {"mla_varlen_bwd": 1, "moe_grouped_up": 3, "moe_indexed_xl": 3,
               "moe_expert_xl": 2, "moe_fused_experts_xl": 2, "moe_routed_xl": 2,
               "moe_routed_shared_xl": 2, "moe_kimi_shared_xl": 1, "lightning_index_fp8": 5}


def sources(modules):
    names = {*modules, "experiment"}
    if "rms_transfer" in names:
        names.add("rms_writeback")
    if "rms_writeback" in names:
        names.update(("rms_native", "rms"))
    if "gla_verified" in names:
        names.update(("gla_fla", "gla_chunk", "gla_recurrent", "fla_oracle"))
    if "delta_verified" in names:
        names.update(("delta_fla", "fla_oracle"))
    if any(name.endswith("_fp8") for name in modules):
        names.add("fp8_bytes")
    if any(name.startswith("dsa_long_") for name in modules):
        names.add("dsa_long")
    if any(name.startswith("kda_long_") for name in modules):
        names.add("kda_long")
    if "gqa_dense_bwd_long" in names:
        names.update(("gqa_bwd_long", "gqa_dense_bwd"))
    if "gqa_bwd_long" in names:
        names.add("gqa_bwd")
    names.update(name.removesuffix("_native") for name in modules if name.endswith("_native"))
    for name, dep in (("state_passing_fix", "state_passing"), ("gqa_lse", "gqa_dense"),
                      ("merge_tile", "merge"), ("hadamard_tile", "hadamard"), ("moe_topk_tile", "moe_topk"),
                      ("mla_varlen_bwd", "mla_varlen"), ("mla_varlen_bwd", "mla_dense_bwd_long"),
                      ("mla_dense_bwd_long", "mla_dense_bwd"), ("moe_shared_large", "moe_fused_more"),
                      ("fft_double", "fft_c2c"), ("lightning_index_fp8", "lightning_index"),
                      ("kv_gather_fp8", "kv_gather"),
                      ("kv_mla_fp8", "kv_write_fp8"), ("kv_write_fp8", "kv_write"),
                      ("gqa_dense_fp8", "gqa_varlen_fp8"), ("gqa_paged_fp8", "gqa_varlen_fp8"),
                      ("gqa_varlen_fp8", "gqa_varlen"), ("gqa_paged_fp8", "gqa_paged_long"),
                      ("mla_paged_fp8", "mla_paged"), ("moe_kimi_shared_xl", "moe_routed_xl"),
                      ("moe_routed_shared_xl", "moe_routed_xl"), ("moe_routed_xl", "moe_fused_more"),
                      ("moe_routed_xl", "moe_fused_experts_xl"), ("moe_routed_xl", "moe_grouped_up"),
                      ("moe_expert_xl", "moe_expert_more"), ("moe_expert_xl", "moe_grouped_up"),
                      ("moe_fused_experts_xl", "moe_fused_experts_more"), ("moe_fused_experts_xl", "moe_grouped_up"),
                      ("moe_indexed_xl", "moe_indexed"), ("moe_indexed_xl", "moe_grouped_up"),
                      ("moe_shared_qwen", "moe_fused_more"), ("moe_shared_qwen", "moe_grouped_up"),
                      ("moe_up_recheck", "moe_grouped_up"), ("moe_grouped_up", "moe_grouped"),
                      ("moe_grouped_large", "moe_grouped"),
                      ("moe_fused_more", "moe_fused_experts_more"),
                      ("moe_fused_experts_more", "moe_fused_experts"), ("moe_fused_experts_more", "moe_expert_more"),
                      ("moe_expert_more", "moe_expert"), ("mamba2", "chunk_scan"),
                      ("moe_fused_experts", "moe_expert"),
                      ("gla_chunk_bwd", "gla_chunk"), ("mla_decode_large", "mla_decode"),
                      ("gqa_paged_long", "gqa_paged"), ("mla_paged_long", "mla_paged"),
                      ("gqa_varlen_more", "gqa_varlen")):
        if name in names:
            names.add(dep)
    if "topp_tile" in names:
        names.add("topp_stable")
    if "amax_tile" in names:
        names.add("amax")
    if "rms_tile" in names:
        names.add("rms")
    if "minp_tile" in names:
        names.add("minp")
    if "topktopp" in names:
        names.update(("topk", "topp"))
    if names & {"topp_fix", "topp_stable"}:
        names.add("topp")
    if "add_guided" in names:
        names.update(("add", "add_cast"))
    if "add_channel" in names:
        names.add("add")
    if "ssd" in names:
        names.add("toolchain")
    if "sampling_probs" in names:
        names.add("sampling_chain")
    if "sampling_chain" in names:
        names.add("sampling_gate")
    return sorted(names)


def hashes(modules=PROFILE):
    if not set(modules) <= PROFILE.keys() | EXTRA.keys():
        raise ValueError("unknown study")
    return {name: hashlib.sha256((HERE / (name + ".py")).read_bytes()).hexdigest()
            for name in sources(modules)}


def pinned_experiment(digest):
    """An old target may only use the exact runner archived at upgrade time."""
    path = HERE / "experiment.py"
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() == digest:
        return data
    if re.fullmatch(r"[a-f0-9]{64}", digest):
        path = HERE / "versions" / (digest + ".py")
        if path.is_file():
            data = path.read_bytes()
            if hashlib.sha256(data).hexdigest() == digest:
                return data
    raise ValueError("reviewed experiment digest differs")


def plan(target, author, now):
    modules = target.get("modules", PROFILE)
    repeat = target.get("repeat")
    if repeat is not None and (not repeat or set(repeat) != set(modules) or len(repeat) != len(modules)):
        raise ValueError("repeat modules differ from the reviewed selection")
    digests = hashes(modules)
    runner = target["hashes"]["experiment"]
    if digests["experiment"] != runner:
        pinned_experiment(runner)
        digests["experiment"] = runner
    if digests != target["hashes"]:
        raise ValueError("reviewed module digests differ")
    rows = []
    for name in modules:
        mod = importlib.import_module("study." + name)
        cases = mod.CASES if repeat is None else repeat[name]
        if repeat is not None and (not cases or len(set(cases)) != len(cases) or not set(cases) <= mod.CASES.keys()):
            raise ValueError(f"invalid repeat cases for {name}")
        for case in cases:
            meta = mod.CASES[case]
            # Full backward and scan workloads materialize much more than the query shape.
            heavy = name in ("mla_dense_bwd", "gla_chunk_bwd", "delta_chunk_bwd", "dsa_dense",
                             "lightning_index", "sampling_chain", "gqa_bwd_long", "gqa_dense_bwd_long",
                             "gqa_paged_long", "mla_paged_long", "gqa_varlen_more", "delta_chunk_forward",
                             "gdn_long") or (name == "selective_scan" and meta["shape"][-1] > 1)
            calls = 1 if heavy or name in LONG_GROUP or math.prod(meta["shape"]) >= 1 << 26 or mod.OP == "TopPMaskFwdOp" else 10
            key = f'pr{target["pr"]}-{target["head"]}-{name}-{case}-{PROTOCOL}'
            rows.append(dict(id=key, op=mod.OP, case=case, module=name, author=author, pr=target["pr"],
                             head=target["head"], sha256=digests[name], experiment_sha=runner,
                             protocol=PROTOCOL, calls=calls,
                             profile=(PROFILE | EXTRA)[name] == case, status="queued", updated=now,
                             reason="待筛选和独立复验", cpu_check="not_run", kb_status="pending_validation",
                             fact_id=None, baseline_samples=[], candidate_samples=[], baseline_us=None,
                             candidate_us=None, environment=DEVICE))
            if repeat is not None:
                rows[-1]["repeat"] = True
            if name in ("rms_writeback", "rms_transfer"):
                rows[-1]["postcheck"] = True
    return sorted(rows, key=lambda r: r["calls"] == 1)


def refresh(state, old, allowed, now, github):
    current = {}
    for path in sorted(state.glob("study-target*.json")):
        target = json.loads(path.read_text(encoding="utf-8"))
        pr = github("/" + str(target["pr"]))
        if (pr["head"]["sha"] == target["head"] and pr["user"]["id"] in allowed
                and (pr["state"] == "open" or pr["merged"]) and not pr["draft"]
                and pr["head"]["repo"]["full_name"] == "Teeeio/advanced_compiler_agent"
                and pr["base"]["ref"] in ("feat/verification-pilot", "feat/idle-tuning-910",
                                           "docs/910-study-evidence", "feat/910-compatibility-sweep",
                                           "feat/910-native-reductions", "docs/910-results-summary",
                                           "feat/910-portability", "feat/910-reference-scan",
                                           "feat/910-transfer-evidence", "feat/910-cross-checks",
                                           "feat/910-extended-validation", "feat/910-long-attention",
                                           "feat/910-large-workloads", "feat/910-packed-gradients",
                                           "feat/910-expert-weights", "feat/910-packed-storage",
                                           "feat/ledger-case-evidence", "feat/910-oracle-replay",
                                           "docs/910-device-receipts", "feat/910-agent-dba", "team")):
            for job in plan(target, pr["user"]["login"], now):
                prev = old.get(job["id"])
                current[job["id"]] = prev if prev and prev["status"] != "superseded" else job
    for key, job in old.items():
        if key not in current and job["status"] != "superseded":
            job.update(status="superseded", kb_status="rejected", reason="试验已替代或撤回", fact_id=None, updated=now)
    old.update(current)
    guided = [j for j in current.values() if j["module"] == "add_guided"
              and j["status"] in ("queued", "blocked")]
    if guided:
        from study import add_guided
        choices = add_guided.proposals(publish(current), current)
        for job in guided:
            if job["case"] in choices:
                job.update(status="queued", guided_by=choices[job["case"]]["strategy"],
                           reason="按同设备、同用例已发布分块扩大搜索")
            else:
                job.pop("guided_by", None)
                job.update(status="blocked", reason="缺少同设备、同用例的已发布分块策略")


def prepare(batch, endpoint, token):
    names = {j["module"] for j in batch}
    runners = {j["experiment_sha"] for j in batch}
    if len(runners) != 1:
        raise ValueError("cannot mix experiment versions")
    files = {name: (HERE / (name + ".py")).read_text(encoding="utf-8")
             for name in sources(names) if name != "experiment"}
    files["experiment"] = pinned_experiment(runners.pop()).decode("utf-8")
    workers = (HERE.parent / "runner.py").read_text(encoding="utf-8")
    client = (HERE.parent / "client.py").read_text(encoding="utf-8")
    return workers + "\n" + client + f"""
def main(jobs):
    import os
    target = Path.cwd() / "pilot-results.json"
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        for name, source in files.items():
            (root / (name + ".py")).write_bytes(source.encode("utf-8"))
        sys.path.insert(0, directory)
        os.chdir(root)
        try:
            import experiment
            if "sampling_gate" in files:
                from sampling_gate import with_distribution
                experiment.validate = with_distribution(experiment.validate)
            experiment.run(jobs, target)
        finally:
            os.chdir(target.parent)
files = {files!r}
manifest = {batch!r}
endpoint = {endpoint!r}
ticket = {token!r}
work()
"""


def valid_times(values, count):
    return isinstance(values, list) and len(values) == count and all(
        type(t) in (int, float) and 0 < t < 1e9 for t in values)


def valid_profile(data):
    if not isinstance(data, dict) or data.keys() != {"baseline", "candidate"}:
        return False
    for p in data.values():
        if (not isinstance(p, dict) or p.keys() != {"tasks", "sum_us", "longest_us", "op_type", "counters"}
                or type(p["tasks"]) is not int or p["tasks"] < 1 or not isinstance(p["op_type"], str)
                or not valid_times([p["sum_us"], p["longest_us"]], 2) or not isinstance(p["counters"], dict)
                or not all(type(v) in (float, int) and math.isfinite(v) for v in p["counters"].values())):
            return False
    return True


def consume(jobs, report, now):
    env = report["environment"]
    versions = dict(s.split("=", 1) for s in env.split() if "=" in s)
    compatible = (report["device"] == DEVICE and len(versions) == env.count("=") and versions.get("CANN") == "9.0.0"
                  and compatible_versions(*(versions.get(k) for k in ("torch", "torch_npu", "tilelang", "CANN")))
                  and set("x86_64 devices=1 rank=75 check=193 NPU-Event-us warmup=3 ABBAx3".split()) <= set(env.split()))
    for row in report["results"]:
        j = jobs.get(row["id"])
        if not j or j["status"] not in ("running", "queued"):
            continue
        if row["head"] != j["head"] or row["sha256"] != j["sha256"]:
            continue
        err = row["error"] if re.fullmatch(r"[A-Za-z_]{1,48}", row["error"]) else "样本或协议不匹配"
        j.update(status="failed", kb_status="rejected", cpu_check=row["cpu_check"], updated=now,
                 environment=DEVICE + " " + env, reason="未通过复验 · " + err)
        data = row.get("study")
        stages = {"preflight": "运行前检查", "timing": "复验计时", "screen": "初筛",
                  "recheck": "第二种子校验", "postcheck": "计时后第三种子校验"}
        if isinstance(data, dict) and isinstance(data.get("stage"), str) and data["stage"] in stages:
            j["reason"] += " · " + stages[data["stage"]]
        if (not compatible or not isinstance(data, dict) or type(data.get("calls")) is not int
                or data["calls"] != j["calls"]):
            continue
        mod = importlib.import_module("study." + j["module"])
        variants = list(mod.variants(j["case"]))
        meta = mod.CASES[j["case"]]
        ranks = data.get("rank_us")
        rejected = data.get("rejected")
        if not isinstance(ranks, dict) or not isinstance(rejected, dict):
            continue
        base, winner = variants[0], data.get("candidate")
        a, b = row["baseline_samples"], row["candidate_samples"]
        if (row["cpu_check"] != "passed" or row["error"] or not valid_times(a, 6) or not valid_times(b, 6)
                or set(ranks) | set(rejected) != set(variants) or set(ranks) & set(rejected)
                or not all(valid_times(values, 3) for values in ranks.values())
                or base not in ranks or winner not in variants[1:] or winner not in ranks):
            continue
        if winner != min((v for v in variants[1:] if v in ranks), key=lambda v: median(ranks[v])):
            continue
        adopted = median(ranks[winner]) < median(ranks[base]) and all(y < x for x, y in zip(a, b))
        kind = {"tilelang": "TileLang", "hybrid": "TileLang 混合", "torch": "框架对照"}[meta["backend"]]
        decision = "保留候选" if adopted else "保留基线"
        reason = "另一个种子下六对耗时均下降" if adopted else "筛选或复验未能一致胜出"
        info = dict(baseline=base, candidate=winner, calls=j["calls"], rank_us=ranks,
                    rejected=rejected, kind=kind, decision=decision, selected=winner if adopted else base)
        if j.get("repeat") or j.get("postcheck"):
            audit = data.get("audit")
            if (not isinstance(audit, dict) or audit.get("postcheck") is not True
                    or audit != dict(seed=389, runner=j["experiment_sha"], postcheck=True)):
                j["reason"] = "未通过复验 · 缺少第三种子通过记录或执行器摘要不符"
                continue
            info["audit"] = audit
        if j["profile"] and valid_profile(data.get("profile")):
            info["profile"] = data["profile"]
        j.update(status="verified", baseline_samples=a, candidate_samples=b, baseline_us=median(a),
                 candidate_us=median(b), kb_status="published", fact_id="measurement-" + j["id"], study=info,
                 reason=f"{kind} · {decision}。{reason}。仅限本次 910B2C 实验。")


# Each family uses the same two implementations across the full dtype cohort.
COHORTS = {"rms_writeback": "有权重 RMSNorm 预填充回写",
           "mla_decode": "共享 KV 头的 MLA 解码", "mha_decode": "MHA 解码页表读取",
           "fft_c2c": "复数 FFT 蝶形分解", "chunk_scan": "SSD 单组分块扫描"}


def publish(jobs):
    facts, groups = [], {}
    repeats = {}
    for j in jobs.values():
        if j["status"] == "superseded":
            continue
        name, case = j["module"], j["case"]
        meta = importlib.import_module("study." + name).CASES[case]
        # Define cohorts before looking at performance. Include failed and slower cases in each veto.
        if j.get("repeat"):
            if j["status"] in ("verified", "failed"):
                repeats.setdefault((name, case, j["sha256"]), []).append(j)
        elif name in COHORTS or name in ("topp_tile", "amax_tile") or (name == "rms" and "-prefill-" in case) or (
                name in ("add", "add_cast") and meta["shape"] == meta["other_shape"]):
            groups.setdefault((name, meta["dtype"], j["head"]), []).append(j)
        if j["status"] != "verified":
            continue
        info = j["study"]
        scope = f'{DEVICE} {meta["shape"]} {meta["dtype"]} {PROTOCOL} calls={j["calls"]}'
        if "audit" in info:
            scope += " postcheck=389"
        if meta.get("large") and meta.get("chunks", 4) > 1:
            scope += f' {meta.get("chunks", 4)} chunks'
        facts.append(dict(id=j["fact_id"], kind="measurement", status="published", device=DEVICE,
                          op=j["op"], case=case, scope=scope, pr=j["pr"], head=j["head"], run_id=j["id"],
                          statement=(f'{info["kind"]}，{info["baseline"]} → {info["candidate"]}。'
                                     f'双种子 CPU 对照通过，复验中位数 {j["baseline_us"]:.3f} → '
                                     f'{j["candidate_us"]:.3f} µs。{info["decision"]}。')))
    lookup = {f["run_id"]: f for f in facts}
    for (name, dtype, _), rows in groups.items():
        if len({j["case"] for j in rows}) < 2 or not all(j["status"] == "verified" for j in rows):
            continue
        if name in COHORTS:
            specs = importlib.import_module("study." + name).CASES
            expected = {case for case, cfg in specs.items() if cfg["dtype"] == dtype}
            if {j["case"] for j in rows} != expected or len({tuple(specs[c]["shape"]) for c in expected}) < 2:
                continue
        methods = {(j["study"]["baseline"], j["study"]["selected"]) for j in rows}
        if len(methods) != 1:
            continue
        base, winner = methods.pop()
        if winner == base:
            continue
        # Repeating the same source cannot create new independent strategies.
        # A failed or contradictory repeat vetoes the entire original cohort.
        if any(r["status"] != "verified" or r["study"]["selected"] != winner
               for j in rows for r in repeats.get((name, j["case"], j["sha256"]), ())):
            continue
        label = COHORTS.get(name) or {"rms": "预填充 RMSNorm 框架对照", "topp_tile": "TopP 混合实现的 16 路累加",
                 "amax_tile": "Amax 分块归约"}.get(name, "等形连续 Add")
        statement = f"仅限 910B2C、{dtype}、{label} 已测形状。相对 {base}，可优先复测 {winner}。"
        if name == "rms_writeback":
            gains = [1 - j["candidate_us"]/j["baseline_us"] for j in rows]
            statement += (f"固定 512 列 FP32 归约，将归一化与回写从 512 扩到 4096 列。"
                          f"2048×4096、2048×8192 的中位耗时降幅为 {min(gains):.2%} 至 {max(gains):.2%}。"
                          "新形状需检查分块整除、片上空间和独立精度，不直接替换。")
        for j in rows:
            facts.append(dict(lookup[j["id"]], id="strategy-" + j["id"], kind="strategy",
                              evidence=sorted(r["id"] for r in rows),
                              statement=statement))
    return facts
