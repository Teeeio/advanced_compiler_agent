# 性能数据

- 生产报告（3 次，均 `status=passed`、correctness 8/8、invalid=0）：
  - `20261217_024635_463301_SSDChunkCouplingFwdOp`（5.214 / 7.524 / 44.372 µs）
  - `20261217_024840_778011_SSDChunkCouplingFwdOp`（5.101 / 7.277 / 42.273 µs）
  - `20261217_024952_053878_SSDChunkCouplingFwdOp`（5.151 / 7.338 / 47.535 µs）
- **3 次逐 case 中位**（`perf.json` 中同时保留 3 次原始值与范围）：
  - mamba2-780m：**5.151 µs**，MBU **50.89%**（range 5.101–5.214，±1.1%）
  - mamba2-2p7b：**7.338 µs**，MBU **71.45%**（range 7.277–7.524，±1.7%）
  - mamba2-grouped-prefill：**44.372 µs**，MBU **106.34%**（range 42.273–47.535；报告注记 `bandwidth-above-nominal-hbm(1.6)`）
  - 全 case 算术平均 MBU **76.23%**；加权 MBU **96.82%**
- 完整逐 case 数据：`perf.json`（含 3 次原始值与 median/aggregate）
- 调优日志：`opt_log.md`（来自 `examples/ssd_chunk_coupling_perf10/perf_opt/`，含 perf1–perf10 及生产采纳记录）
- 结构化记录：`perf_records.jsonl`（append-only，含 baseline/final/候选/3 次 merged）
- **口径**：T_op = 一次算子调用内全部 launch 的 kernel Task Duration 之和；MFU/MBU 按报告 acceptance。
- **说明**：3 次中位已补齐；grouped 单次波动 42.273–47.535 µs，属跨窗口/整机波动；grouped/2p7b 生成源码与 perf10 前逐字节相同，无代码回退。
- **仍缺**：GPU 同 shape/同 dtype 参考实现对照（本机无 GPU）。
