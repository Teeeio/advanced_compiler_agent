# 性能数据

- 生产报告（3 次，均 `status=passed`、correctness 8/8、invalid=0）：
  - `20261217_070307_284283_SSDChunkCouplingFwdOp`：5.211 / 7.658 / 34.888 µs
  - `20261217_070413_567020_SSDChunkCouplingFwdOp`：5.132 / 7.287 / 35.874 µs
  - `20261217_070519_914427_SSDChunkCouplingFwdOp`：5.143 / 7.336 / 35.192 µs
- **3 次逐 case 中位**（`perf.json` 中保留 3 次原始值与范围）：
  - mamba2-780m：**5.143 µs**，MBU **50.97%**（range 5.132–5.211）
  - mamba2-2p7b：**7.336 µs**，MBU **71.47%**（range 7.287–7.658；同窗口受控 A/B −4.24%，8/9 配对同向）
  - mamba2-grouped-prefill：**35.192 µs**，MBU **134.08%**（range 34.888–35.874；中位达成 2.145 TB/s，报告注记 `bandwidth-above-nominal-hbm(1.6)`）
  - 全 case 算术平均 MBU **85.51%**；加权 MBU **115.48%**
- 逐 case 优化来源：780m ← perf10 row-panel 组合双缓冲；grouped ← perf11 persistent 组合双缓冲 + perf13 persistent 角块 SimdVF + 局部 zh=16；2p7b ← perf12 half-panel 重块静态展开 + 每任务 L1 staging/MTE2 预取 + 局部 zh=16。
- 完整逐 case 数据：`perf.json`；调优日志：`opt_log.md`（perf1–perf13 与生产采纳）；结构化记录：`perf_records.jsonl`（append-only）。
- **口径**：T_op = 一次算子调用内全部 launch 的 kernel Task Duration 之和；MFU/MBU 按报告 acceptance。
- **仍缺**：GPU 同 shape/同 dtype 参考实现对照（本机无 GPU）。
