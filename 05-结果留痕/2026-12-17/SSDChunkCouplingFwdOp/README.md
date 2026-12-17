# SSDChunkCouplingFwdOp 验收留痕（2026-12-17）

- 交付包：`03-算子交付/SSDChunkCouplingFwdOp/`
- 生产报告（3 次中位）：`20261217_024635_463301_SSDChunkCouplingFwdOp` / `20261217_024840_778011_SSDChunkCouplingFwdOp` / `20261217_024952_053878_SSDChunkCouplingFwdOp`
- 判定路径：`exempt`（带宽/实测地板豁免；MFU 名义线不适用）
- 正确性：8/8（3 次报告均 passed、invalid=0）
- 3 次中位：780m 5.151 µs / MBU 50.89%；2p7b 7.338 µs / MBU 71.45%；grouped 44.372 µs / MBU 106.34%
- 平均 MBU：算术 76.23%，加权 96.82%
- perf10 采纳：`cvh/coh` UB 双缓冲 + `x1/y1` L0 双缓冲，780m 5.636→5.151 µs（−8.6%）；grouped/2p7b 生成源码逐字节未变
- 限制：GPU 参考对比未做（本机无 GPU）。
