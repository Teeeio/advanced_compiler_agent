# SSDChunkCouplingFwdOp 验收留痕（2026-12-17）

- 交付包：`03-算子交付/SSDChunkCouplingFwdOp/`
- 最终部署件：`256677b3…`（perf10 row-panel + perf11/13 persistent + perf12 half-panel 组合）
- 生产报告（3 次中位）：`20261217_070307_284283_SSDChunkCouplingFwdOp` / `20261217_070413_567020_SSDChunkCouplingFwdOp` / `20261217_070519_914427_SSDChunkCouplingFwdOp`
- 判定路径：`exempt`（带宽/实测地板豁免；MFU 名义线不适用）
- 正确性：8/8（3 次报告均 passed、invalid=0）
- 3 次中位：780m 5.143 µs / MBU 50.97%；2p7b 7.336 µs / MBU 71.47%；grouped 35.192 µs / MBU 134.08%（2.145 TB/s）
- 平均 MBU：算术 85.51%，加权 115.48%
- 关键改动：perf10 row-panel 组合双缓冲；perf11 persistent 组合双缓冲；perf12 half-panel heavy 展开+L1 staging/MTE2 预取+zh=16；perf13 persistent 角块 SimdVF+局部 zh=16
- 限制：GPU 参考对比未做（本机无 GPU）。
