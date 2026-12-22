"""在 CPU 执行清单内可独立运行的小规格参考。只用于已审阅的仓库副本。

按规格张量合计字节数选例，例外记录在 selection。只验证参考能否生成输出，
不执行算子、正确性对拍或性能测试。可通过 PYTHONPATH 提供仓库锁定的 einops。
"""
import csv
import importlib
import importlib.metadata
import importlib.util
import json
import math
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUTPUT = ROOT / "reports/verification/910b2c-study/cpu-reference.csv"
ASCEND, GPU = "TileOPs-ascend950", "TileOPs"
MIB = 1 << 20

# 保留清单中的原始形状与 dtype，避开会超预算或在本机 CPU 不支持的最小用例。
ALTERNATIVES = {
    "GQAVarlenFwdOp": ("llama-8b-uniform", "gpt-oss-sink-mixed 的各个 FP32 分数矩阵占 256 MiB"),
    "GQAPagedFwdOp": ("gpt-oss-sink-mixed", "qwen-fp8kv-ragged-rope 的 FP8 索引不支持 index_cpu"),
}

# 按 benchmarks/_cases/attention.py 逐个导入，避免未安装的 einops 阻塞其他注意力参考。
ATTENTION = {
    "DSAPagedFwdOp": "dsa.DSAPagedCall",
    "DSADenseFwdOp": "dsa.DSADecodeCall",
    "FP8LightningIndexerFwdOp": "fp8_lightning_indexer.FP8LightningIndexerCall",
    "GQABwdOp": "gqa.bwd.GQABwdCall",
    "GQADenseBwdOp": "gqa.dense_bwd.GQADenseBwdCall",
    "GQADenseWithLSEFwdOp": "gqa.dense.GQADenseWithLSECall",
    "GQAPagedFwdOp": "gqa.paged.GQAPagedCall",
    "MHADecodePagedWithKVCacheFwdOp": "mha.MHADecodePagedCall",
    "MLADecodeWithKVCacheFwdOp": "mla.MLADecodeCall",
    "MLADenseBwdOp": "mla.MLADenseBwdCall",
    "MLAVarlenBwdOp": "mla.MLAVarlenBwdCall",
    "MLAKVCacheWriteFwdOp": "mla_cache_write.MLAKVCacheWriteCall",
    "MLAPagedFwdOp": "mla.MLAPagedCall",
    "MLAVarlenFwdOp": "mla.MLAVarlenCall",
    "MergeAttentionStatesFwdOp": "merge_states.MergeAttentionStatesCall",
    "NSACompressedVarlenFwdOp": "nsa.NSACompressedFwdCall",
    "NSATopKVarlenFwdOp": "nsa.NSATopKCall",
    "NSAVarlenFwdOp": "nsa.NSAFwdCall",
    "PagedKVCacheGatherFwdOp": "paged_cache_gather.PagedKVCacheGatherCall",
    "PagedKVCacheWriteFwdOp": "paged_cache_write.PagedKVCacheWriteCall",
    "TopKSelectFwdOp": "topk_select.TopKSelectCall",
}


def workload(op, family, call):
    if op == "HadamardTransformFwdOp":
        # 原参考只在 base_order > 1 时调用交付实现提供的基矩阵。
        # 纯蝶形用例隔离未使用的导入，不提供任何替代计算。
        from types import SimpleNamespace
        from unittest.mock import patch
        if call.arguments({}).get("base_order", 1) != 1:
            raise ValueError("此用例需要交付实现的基矩阵")
        with patch.dict(sys.modules, {"tileops.transform": SimpleNamespace(HadamardTransformFwdOp=None)}):
            from benchmarks._cases.transform import ENTRIES
            return ENTRIES[op].workload(call)
    if family == "attention":
        if op == "GQADenseFwdOp":
            factory = ("gqa.dense.GQADensePrefillCall" if call.present("q_scale") or call.present("rope_cos")
                       else "gqa.dense.GQADenseDecodeCall")
        elif op == "GQAVarlenFwdOp":
            factory = "gqa.varlen.GQAVarlenScaledCall" if call.present("q_scale") else "gqa.varlen.GQAVarlenCall"
        else:
            factory = ATTENTION[op]
        mod, cls = factory.rsplit(".", 1)
        return getattr(importlib.import_module("workloads.attention." + mod), cls)(call)
    if op == "FP8QuantPerTokenGroupFwdOp":
        from workloads.quantization.fp8_quant import FP8QuantWorkload
        return FP8QuantWorkload.from_call(call)
    if family == "sequence_modeling":
        family = "mhc" if op.startswith("MHC") else "engram"
    return importlib.import_module("benchmarks._cases." + family).ENTRIES[op].workload(call)


def skip_reason(op, size):
    if op == "MoEGroupedGemmFP8FwdOp":
        return "权重、展开系数和乘积各约 384 MiB，FP32 反量化超出 1 GiB"
    if op == "SSDChunkScanFwdOp":
        return "按头展开和衰减计算的四份矩阵约 768 MiB，叠加输入、状态与输出后接近 1 GiB"
    if op == "Mamba2FwdOp":
        return "按头展开衰减矩阵与分块状态，临时量可能超过单例 1 GiB 预算"
    if size >= 1024 * MIB:
        return "最小用例规格张量已超过 1 GiB"
    if size > 256 * MIB:
        return "规格张量超过 256 MiB，另需为 FP32 展开和梯度预留空间"
    return ""


def shape(t):
    if t is None:
        return "None"
    if isinstance(t, (tuple, list)):
        return "|".join(shape(x) for x in t)
    if t.device.type != "cpu":
        raise ValueError("非 CPU 张量")
    return f"{str(t.dtype).removeprefix('torch.')}[{','.join(map(str, t.shape))}]"


class ReferenceOnly:
    def find_spec(self, fullname, path, target=None):
        if fullname in ("tileops.ops", "tileops.kernels", "tileops.transform", "tilelang", "fla", "triton"):
            raise ImportError(f"禁止在独立参考中导入 {fullname}", name=fullname)


def setup(tree, threads):
    sys.meta_path.insert(0, ReferenceOnly())
    sys.path[:0] = [str(ROOT / tree / "src"), str(ROOT / tree)]
    import torch
    from tileops.manifest import load_adts, load_manifest
    from workloads.device import set_run_device
    if tree == ASCEND:
        from tileops.manifest.workload import entry_plan, instantiate, DTYPE_BITS
    else:
        from tileops.manifest._workload import entry_plan, instantiate, DTYPE_BITS
    torch.set_num_threads(threads)
    set_run_device("cpu")
    # 两份 sequence_metadata 只用 tilelang.cdiv。限定导入原仓库无依赖的整数数学模块，
    # 不触发 tilelang 包的编译器初始化，其他模块仍禁止导入 tilelang。
    helper = ROOT / "tilelang-mlir-ascend-950/tilelang/math/__init__.py"
    spec = importlib.util.spec_from_file_location("tilelang", helper)
    math_only = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(math_only)
    sys.modules["tilelang"] = math_only
    try:
        importlib.import_module("workloads.sequence_metadata")
    finally:
        del sys.modules["tilelang"]
    return load_manifest(), load_adts(), entry_plan, instantiate, DTYPE_BITS


def run(tree, ops, *, large=False):
    entries, adts, entry_plan, instantiate, DTYPE_BITS = setup(tree, 8 if large else 1)
    import torch
    try:
        einops = importlib.metadata.version("einops")
    except importlib.metadata.PackageNotFoundError:
        einops = ""
    for op in ops:
        if op not in entries or (tree == ASCEND and op == "NSAVarlenFwdOp"):
            continue
        entry = entries[op]
        plan = entry_plan(op, entry, adts, resolve=False)
        # GPU 版的大型索引元数据可延迟至选中最小用例后生成。
        options = {"metadata": False} if tree == GPU else {}
        choices = []
        label, selection = ALTERNATIVES.get(op, (None, "规格张量合计最小"))
        if op == "NSAVarlenFwdOp":
            selection = "昇腾参考按头展开 K/V 超过 1 GiB，使用 TileOPs 原分块参考"
        elif op == "HadamardTransformFwdOp":
            selection = "仅 base_order=1 的原始蝶形参考，隔离未使用的 tileops.transform 导入"
        elif op in ("DeltaNetChunkBwdOp", "GLAChunkBwdOp"):
            selection = "最小用例，仅运行 gen_inputs 与可微前向重算，不执行基准的前向内核"
        for spec in entry["workloads"]:
            if label and spec["label"] != label:
                continue
            for dtype in spec.get("dtype_cases", [{}]):
                call = instantiate(plan, spec, dtype, **options)
                size = sum(math.prod(s) * DTYPE_BITS[d] // 8 for s, d in call.tensors.values())
                choices.append((size, call.case_id, spec, dtype, call.tensors))
        size, case, spec, dtype, tensors = min(choices, key=lambda x: x[:2])
        reason = "" if large else skip_reason(op, size)
        row = dict(op=op, source=tree, case=case, selection=selection, spec_bytes=size, status="skipped", reason=reason,
                   reference="", seed=75, torch=torch.__version__, einops=einops, cpu_inputs="", cpu_outputs="",
                   spec_tensors="|".join(f"{name}={dt}{list(dims)}" for name, (dims, dt) in tensors.items()))
        if not reason:
            torch.random.default_generator.manual_seed(75)
            try:
                stage = "加载参考"
                call = instantiate(plan, spec, dtype)
                ref = workload(op, entry["family"], call)
                row["reference"] = ref.ref_program.__module__ + "." + ref.ref_program.__qualname__
                stage = "生成输入"
                args = ref.gen_inputs()
                row["cpu_inputs"] = shape(args)
                stage = "执行参考"
                row["cpu_outputs"] = shape(ref.ref_program(*args))
                row["status"] = "cpu_reference_ran"
                del args, ref
            except (ImportError, RuntimeError, ValueError, AttributeError, TypeError, KeyError, AssertionError) as exc:
                # 原始异常可能包含本地路径或环境信息，只保留阶段、错误类型和已知依赖。
                reason = f"{stage}失败，{type(exc).__name__}"
                if isinstance(exc, ImportError) and exc.name == "fla":
                    reason = "参考需要 FLA 外部内核，CPU 测试禁止加载"
                elif isinstance(exc, ImportError) and exc.name == "einops":
                    reason = "缺少 einops"
                row.update(status="unavailable", reason=reason)
        if large:
            import resource
            row["peak_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024
        print(json.dumps(row), flush=True)


def large_references():
    """在有足够可用内存的 Linux 主机补测本地因内存跳过的原始用例。"""
    with OUTPUT.open(encoding="utf-8") as f:
        pending = [r for r in csv.DictReader(f) if r["status"] == "skipped"]
    target = OUTPUT.with_name("cpu-large.csv")
    partial = target.with_suffix(".partial")
    with partial.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["op", "case", "status", "cpu_outputs", "torch", "einops", "seconds", "peak_mib"])
        for item in sorted(pending, key=lambda r: int(r["spec_bytes"])):
            start = time.monotonic()
            op = item["op"]
            print("RUN", op, flush=True)
            raw = subprocess.check_output([sys.executable, "-B", __file__, item["source"], op, "--large"])
            row = json.loads(raw)
            if any(row[k] != item[k] for k in ("op", "case", "source", "spec_tensors")):
                raise ValueError(f"{op} 输入规格与本地清单不符")
            writer.writerow([op, row["case"], row["status"], row["cpu_outputs"], row["torch"],
                             row["einops"], round(time.monotonic() - start, 1), row["peak_mib"]])
            f.flush()
            print("DONE", op, row["status"], row["reason"], row["peak_mib"], flush=True)
    partial.replace(target)


def main():
    remaining = {p.parent.name for p in (ROOT / "operators").glob("*/MANIFEST.yaml")}
    rows = []
    # 反向注意力单独运行，避免叠加前序参考的内存缓存。
    backward = remaining & {"GQABwdOp", "GQADenseBwdOp"}
    for tree, batch in ((ASCEND, backward), (ASCEND, remaining), (GPU, remaining)):
        if not remaining:
            break
        output = subprocess.check_output([sys.executable, "-B", __file__, tree, *sorted(batch)])
        for line in output.splitlines():
            row = json.loads(line)
            remaining.remove(row["op"])
            rows.append(row)
    if remaining:
        raise ValueError(f"两份规格都未覆盖 {sorted(remaining)}")
    with OUTPUT.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda r: r["op"]))
    print(Counter(r["status"] for r in rows))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] in (ASCEND, GPU):
        if sys.argv[-1] == "--large":
            run(sys.argv[1], sys.argv[2:-1], large=True)
        else:
            run(sys.argv[1], sys.argv[2:])
    elif sys.argv[1:] == ["--large"]:
        large_references()
    else:
        main()
