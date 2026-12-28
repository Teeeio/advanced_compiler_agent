# MoEGroupedGemmFwdOp 复现说明

本目录保存候选实现，按 `TileOPs-ascend950/src/` 的相对路径组织：

- `src/tileops/kernels/ascend/gemm/grouped.py`
- `src/tileops/kernels/ascend/moe/grouped_gemm.py`
- `src/tileops/kernels/moe/call_spec.py`
- `src/tileops/ops/moe/routed_expert/fused_routed_expert.py`
- `src/tileops/ops/moe/staged.py`

## 环境

Ascend950PR_9579；CANN、RUNTIME、COMPILER、TOOLKIT、OPP 均为 9.2.0，DRIVER 为 25.7.rc1.10；Python 3.12.9；torch 2.13.0+cpu；torch_npu 2.13.0.rc1；TileLang 0.1.15。完整记录见上一级 `environment.json`。

## 加载与复验

在独立目录检出公开仓库 `xiaolv-667/advanced_compiler_agent` 的提交 `43376c19a37a2e508d2741dd9140585365466ef1` 中的 `TileOPs-ascend950` 目录，把本目录下的 `src/` 按同名相对路径覆盖到 `TileOPs-ascend950/src/`，保留其余模块。目录中包含分组矩阵乘共享程序、MoE 分组 GEMM 适配层和调用规格的配套修改，须一并覆盖。

```bash
cd TileOPs-ascend950
python scripts/benchmark_ascend.py --owner wangyikang/verify \
  --run-dir /tmp/mgm-verify --op MoEGroupedGemmFwdOp --verify-only
```

全部 17 个官方用例应验证通过。`masked` 布局只对有效行做数值比较，官方记录中的 `max_abs_err` 字段保留填充哨兵值 `3.3895313892515355e+38`；其余用例为常规输出误差。`results.jsonl` 中逐例保留官方 seed、正确性记录和 15 个 profiler 样本。

## 计时口径与已知限制

本提交的逐例计时使用同一版源码和 `environment.json` 指纹采集：每例先预热 3 次，再独立采样 15 次；每次采样前刷洗 1 GiB 缓存，取 `torch_npu.profiler` 原始设备 FFTS 轨迹的设备忙碌时间区间并集均值。当前记录未锁频，`protocol` 标为 `development-only-unlocked`；它不是 `ascend950-profiler-locked-v1` 的正式锁频记录。正式复测请在获准独占的 950PR 上提供站点批准的 `--clock-config`，并核对 `receipt.json` 的 `status=passed` 与 `verify_only=false`。

17 例等权平均 MBU 为 95.388%（平均 4350.41 µs）。部分 decode 用例因输出写入被 L2 吸收而略高于 100% MBU，例如 `ds-v3-decode-down-bfloat16` 101.85%；大预填用例按默认 L2 策略或显式流式策略写入，MBU 在 89%～100% 之间。最低的三例为 `qwen3-30b-ep8-decode-bfloat16`（78.06%）、`qwen3-30b-ep8-routed256-bfloat16`（87.61%）和 `gpt-oss-120b-t4096-down-bfloat16`（89.27%）。
