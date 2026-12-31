# EngramGateConvFwdOp 候选复现说明（AscendNPU-IR，S3 开发实测）

来源：旧交付优化版本（r4 final，perf_opt 内核），原 S1 快照缺少基线模块导致包导入报错，本轮修正 `engram_gate_conv_kernel/__init__.py` 使 perf_opt 内核可直接加载，并补齐官方 4 例实测。

## 加载与复现

- 环境：Ascend950PR_9579、CANN 全部 9.2.0、Python 3.12.9、torch 2.13.0+cpu、torch_npu 2.13.0rc1、TileLang 0.1.15。
- 将 TileOPs-ascend950 目录及其 `src` 加入 `PYTHONPATH`，将 `candidate/src/tileops` 追加到 `tileops.__path__`、`candidate/src/tileops/kernels/sequence_modeling` 追加到 `tileops.kernels.sequence_modeling.__path__` 后，使用 `runner.py` 的 `factory(op_name, case)`（标签 `ascendnpuir`）。
- 4 例逐输出校验全部通过：Fwd 最大绝对误差约 0.00012～0.00098；Bwd 约 0.00047～0.00603（均在官方逐输出容差内）。
- 计时：1 GiB 刷洗、预热 3 次、采样 15 次、设备忙碌区间并集均值（未锁频 `development-only-unlocked`）。4 例等权平均 MBU 6.98%、MFU 0.08%，平均耗时 7.21 微秒；目标 MBU 90%（新要求）未达。

## 已知限制

4 个用例声明字节仅 0.09～3.57 MB，启动和固定流水开销占主导；按当前用例和硬件峰值，MBU 理论上限也远低于 90%。仅对官方 4 例形状验证。
