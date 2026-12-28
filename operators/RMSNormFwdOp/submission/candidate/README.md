# RMSNormFwdOp 复现说明

本目录保存候选实现，按 `TileOPs-ascend950/src/` 的相对路径组织：

- `src/tileops/kernels/ascend/norm/rms_norm.py`
- `src/tileops/kernels/ascend/norm/_rms_dispatch.py`
- `src/tileops/kernels/ascend/norm/_rms_grouped_inverse.py`
- `src/tileops/kernels/ascend/norm/_rms_inplace.py`
- `src/tileops/kernels/ascend/norm/_rms_resident.py`

## 环境

Ascend950PR_9579；CANN、RUNTIME、COMPILER、TOOLKIT、OPP 均为 9.2.0，DRIVER 为 25.7.rc1.10；Python 3.12.9；torch 2.13.0+cpu；torch_npu 2.13.0.rc1；TileLang 0.1.15。完整记录见上一级 `environment.json`。

## 加载与复验

在独立目录检出公开仓库 `xiaolv-667/advanced_compiler_agent` 的提交 `43376c19a37a2e508d2741dd9140585365466ef1` 中的 `TileOPs-ascend950` 目录。将本目录下的 `src/` 按同名相对路径覆盖到 `TileOPs-ascend950/src/`；这五个文件与该公开快照中的对应文件字节一致，保留其余模块即可。每个算子单独装载，不要混入其它候选。

```bash
cd TileOPs-ascend950
python scripts/benchmark_ascend.py --owner wangyikang/verify \
  --run-dir /tmp/rmsnorm-verify --op RMSNormFwdOp --verify-only
```

全部 34 个官方用例应验证通过并检查唯一输出。`results.jsonl` 中逐例保留官方 seed、全部输出检查结果和 15 个 profiler 样本。

## 计时口径与已知限制

本提交的逐例计时使用同一版源码和 `environment.json` 指纹采集：每例先预热 3 次，再独立采样 15 次；每次采样前刷洗 1 GiB 缓存，取 `torch_npu.profiler` 原始设备 FFTS 轨迹的设备忙碌时间区间并集均值。当前记录未锁频，`protocol` 标为 `development-only-unlocked`；它不是仓库正式计时协议的 `ascend950-profiler-locked-v1` 记录。正式复测请在获准独占的 950PR 上提供站点批准的 `--clock-config`，并核对 `receipt.json` 的 `status=passed` 与 `verify_only=false`。

按官方声明字节和 1.6 TB/s 名义带宽换算，34 例等权平均 MBU 为 105.618%。该数值包含 L2 写回缓存影响：工作集小于 128 MiB L2 时，输出写回可部分停留在 L2，而声明字节已经计入；它不代表真实 HBM 带宽超过 1.6 TB/s。大工作集用例（如 `quack-throughput-65536-bfloat16`）约 90% MBU，贴近实测 1:1 拷贝地板。
