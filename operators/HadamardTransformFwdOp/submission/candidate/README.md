# HadamardTransformFwdOp 复现说明

本目录保存候选实现，按 `TileOPs-ascend950/src/` 的相对路径组织：

- `src/tileops/kernels/ascend/transform/hadamard.py`
- `src/tileops/kernels/ascend/transform/hadamard_fp16.py`
- `src/tileops/kernels/ascend/transform/hadamard_nonpow2.py`
- `src/tileops/kernels/ascend/transform/hadamard_prefill8192.py`
- `src/tileops/kernels/ascend/transform/hadamard_schedule.py`

## 环境

Ascend950PR_9579；CANN、RUNTIME、COMPILER、TOOLKIT、OPP 均为 9.2.0，DRIVER 为 25.7.rc1.10；Python 3.12.9；torch 2.13.0+cpu；torch_npu 2.13.0.rc1；TileLang 0.1.15。完整记录见上一级 `environment.json`。

## 加载与复验

在独立目录检出公开仓库 `xiaolv-667/advanced_compiler_agent` 的提交 `43376c19a37a2e508d2741dd9140585365466ef1` 中的 `TileOPs-ascend950` 目录，把本目录下的 `src/` 按同名相对路径覆盖到 `TileOPs-ascend950/src/`，保留其余模块。`hadamard.py` 会按形状分发到预填双缓冲路径、持久化预填路径和非 2 次幂单内核双 Cube 路径。

```bash
cd TileOPs-ascend950
python scripts/benchmark_ascend.py --owner wangyikang/verify \
  --run-dir /tmp/hadamard-verify --op HadamardTransformFwdOp --verify-only
```

全部 7 个官方用例应验证通过并检查唯一输出。`results.jsonl` 中逐例保留官方 seed、正确性记录和 15 个 profiler 样本。

## 计时口径与已知限制

本提交的逐例计时使用同一版源码和 `environment.json` 指纹采集：每例先预热 3 次，再独立采样 15 次；每次采样前刷洗 1 GiB 缓存，取 `torch_npu.profiler` 原始设备 FFTS 轨迹的设备忙碌时间区间并集均值。当前记录未锁频，`protocol` 标为 `development-only-unlocked`；它不是 `ascend950-profiler-locked-v1` 的正式锁频记录。正式复测请在获准独占的 950PR 上提供站点批准的 `--clock-config`，并核对 `receipt.json` 的 `status=passed` 与 `verify_only=false`。

7 例等权平均 MBU 为 98.519%（平均 29.67 µs）。**L2 缓存口径告警**：预填充用例（`llama-8b-prefill-float16` 128.49%、`llama-8b-prefill-bfloat16` 128.89%、`llama-70b-prefill-bfloat16` 115.54%）以及既有 `llama3-head-dim-bfloat16`（174.88%）使用输出写回 L2 的缓存策略（`NORMAL_RED`，生成代码为 `asc_store_l2_cache_mode(3)`），输出写回被 128 MiB L2 吸收，因此按声明字节计算的 MBU 超过 100%；该数值不能解读为超过 1.6 TB/s HBM 带宽，写穿口径下预填充约 80%～90%。`llama-8b-decode-bfloat16`（20.88%）与 `llama-70b-decode-bfloat16`（29.65%）受小形状固定启动开销限制。
