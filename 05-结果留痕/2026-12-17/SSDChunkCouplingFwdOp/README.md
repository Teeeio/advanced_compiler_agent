# SSDChunkCouplingFwdOp 验收留痕（2026-12-17）

- 交付包：`03-算子交付/SSDChunkCouplingFwdOp/`
- 最终部署件：`fbe122d4…`（perf10/11/12 三 case 组合：row-panel + persistent + half-panel）
- 生产报告（6 次中位）：`20261217_042211_476962_SSDChunkCouplingFwdOp` / `20261217_042321_148097_SSDChunkCouplingFwdOp` / `20261217_042430_761184_SSDChunkCouplingFwdOp` / `20261217_042638_837110_SSDChunkCouplingFwdOp` / `20261217_042751_925983_SSDChunkCouplingFwdOp` / `20261217_042859_582125_SSDChunkCouplingFwdOp`
- 判定路径：`exempt`（带宽/实测地板豁免；MFU 名义线不适用）
- 正确性：8/8（6 次报告均 passed、invalid=0）
- 6 次中位：780m 5.0485 µs / MBU 51.93%；2p7b 7.3535 µs / MBU 71.30%（同窗口受控 A/B −4.24%，8/9 配对）；grouped 38.616 µs / MBU 122.22%
- 平均 MBU：算术 81.82%，加权 107.90%
- 6 次范围：780m 4.999–5.556；2p7b 7.140–7.756；grouped 37.532–39.723 µs
- 限制：GPU 参考对比未做（本机无 GPU）。
