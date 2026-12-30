# PagedKVCacheWriteFwdOp 候选复现说明（AscendNPU-IR）

本目录保存候选实现，按 `TileOPs-ascend950/src/` 的相对路径组织，仅覆盖一个文件：

- `src/tileops/kernels/ascend/attention/paged_cache_write.py`：`AscendPagedKVCacheWriteKernel` 完整替换实现（staged row-tile DMA、`WBH_FV` 写 L2 提示、16-bit `NOTALLOC_KEEP` 读提示、FP8 2/4-tile 流水与合并 K/V 小例路径）。

## 环境

Ascend950PR_9579；CANN、RUNTIME、COMPILER、TOOLKIT、OPP 均为 9.2.0，DRIVER 26.2.rc1；Python 3.12.9；torch 2.13.0+cpu；torch_npu 2.13.0.rc1；TileLang 0.1.15。完整记录见上级 `environment.json`（`development-only-unlocked`：复用官方 `verify` 与 `ProfilerTimer` 的 3 warmup / 15 repeats / 1 GiB flush / 设备忙时区间并集均值；站点 guard 和锁频在该多卡容器不可用）。

## 加载与复验

在公开仓库 `Teeeio/advanced_compiler_agent` 的 `team` 快照中，把本目录 `src/` 按同名相对路径覆盖到 `TileOPs-ascend950/src/`：

```bash
cp -r candidate/src/. TileOPs-ascend950/src/
```

然后可从仓库根目录做静态检查：

```bash
python -B scripts/stages/check.py PagedKVCacheWriteFwdOp --seal
python -B scripts/stages/check.py PagedKVCacheWriteFwdOp
python -B scripts/stages/check.py PagedKVCacheWriteFwdOp --preview
```

真机运行官方用例：在 `TileOPs-ascend950` 目录调用 `benchmarks.ascend.runner`（或在 950PR 站点用 `scripts/benchmark_ascend.py --op PagedKVCacheWriteFwdOp`）。当前 `team` 快照有两处与本算子无关/环境相关的坑，本地测量驱动只在驱动层做了不改容差的等价处理，未修改仓库源文件：

1. `GLAChunkFwdOp` 在 `linear_attention/gla_chunk_fwd.py` 与 `sequence_modeling/gla_chunk.py` 重复注册，触发 `tileops.ascend` 后端 all-or-nothing 回滚；驱动跳过了该重复注册。
2. `torch_npu` 的 `aclnnIndexPutImpl` / `aclnnIsClose` / `_unchanged` 不支持 `float8_e4m3fn`：官方 `workloads/attention/paged_cache_write.py` 的 FP8 参考散布改为同一 `uint8` 位视图写回，Exact 比较把两个 fp8 输出提升到 float32（每个 e4m3 值在 f32 精确，`rtol=0, atol=0, equal_nan=True` 不变），输入保持检查用 `uint8` 逐位比较。16-bit 参考与其它路径保持原样。

## 用例范围与口径

官方 7 例全部覆盖（见上级 `results.jsonl`）：`llama-8b-decode-*`、`llama-8b-prefill-bfloat16-bfloat16`、`qwen3-235b-fp8-*`、`gpt-oss-120b-bfloat16-bfloat16`、`odd-tokens-and-page-float16-float16`。每例 15 个设备忙时并集样本取均值，MBU = 冻结 `declared_bytes ÷ 均值秒 ÷ 1.6e12 × 100`。

## 已知限制

- 平均 MBU 48.85%（另一干净轮 48.53%），低于 90%；7 例中 4 例为 <1.1 MB 的启动/调度地板用例，等权均值理论上限约 63%（见 experience）。
- 开发口径 `development-only-unlocked`，尚未锁频；正式验收需在独占、锁频 950PR 上按 `ascend950-profiler-locked-v1` 复测。
- 参考/比较驱动层对 torch_npu FP8 限制的绕行建议由共享 tree 修复（与 PR #51 对 gather 的修法同类），候选实现不依赖该绕行。
