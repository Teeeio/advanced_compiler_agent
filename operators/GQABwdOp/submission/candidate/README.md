# GQABwdOp 复现说明

本目录保存候选实现，按 `TileOPs-ascend950/src/` 的相对路径组织：

- `src/tileops/kernels/ascend/attention/gqa_bwd.py`
- `src/tileops/kernels/ascend/attention/gqa_bwd_fused.py`

## 环境

Ascend950PR_9579；CANN、RUNTIME、COMPILER、TOOLKIT、OPP 均为 9.2.0，DRIVER 为 25.7.rc1.10；Python 3.12.9；torch 2.13.0+cpu；torch_npu 2.13.0.rc1；TileLang 0.1.15。完整记录见上一级 `environment.json`。

## 加载与复验

在独立目录检出公开仓库 `xiaolv-667/advanced_compiler_agent` 的提交 `43376c19a37a2e508d2741dd9140585365466ef1` 中的 `TileOPs-ascend950` 目录，把本目录下的 `src/` 按同名相对路径覆盖到 `TileOPs-ascend950/src/`，保留其余模块。每个算子单独装载。

```bash
cd TileOPs-ascend950
python scripts/benchmark_ascend.py --owner wangyikang/verify \
  --run-dir /tmp/gqabwd-verify --op GQABwdOp --verify-only
```

全部 16 个官方用例应验证通过并检查全部 3 个输出。

## 计时口径与已知限制

本提交的逐例计时使用同一版源码和 `environment.json` 指纹采集：每例先预热 3 次，再独立采样 15 次；每次采样前刷洗 1 GiB 缓存，取 `torch_npu.profiler` 原始设备 FFTS 轨迹的设备忙碌时间区间并集均值。当前记录未锁频，`protocol` 标为 `development-only-unlocked`；它不是 `ascend950-profiler-locked-v1` 的正式锁频记录。正式复测请在获准独占的 950PR 上提供站点批准的 `--clock-config`，并核对 `receipt.json` 的 `status=passed` 与 `verify_only=false`。

16 例等权平均 MBU 约 32.499%（以官方 MBU 口径为准），低于 90% 目标；该反向为大计算量算子，此前内部以 MFU 诊断优化，耗时从 5472.9 µs 降到 387.2 µs。
