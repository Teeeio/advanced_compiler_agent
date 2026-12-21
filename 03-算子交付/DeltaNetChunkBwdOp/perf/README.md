# 性能

- MFU：`0.069`（6.900%）
- MBU：`0.249`（24.90%）
- 达标线：`0.9`
- 是否达标：`false`
- 判据：访存受限型按 MBU
- 口径：v3 净冷（512 MiB fp16 读扫描、kernel-only 中位、HBM 1.6T、按单元/dtype 分母、全 case 时间加权）
- 数据源：`reports/DeltaNetBwd-深度诊断底料包-20261209/DeltaNetBwd-最终收口-20261216.md`
- 逐 case：`per_case.json`
- 说明：访存受限型；v3 净冷 MBU 约 24.9% < 90%；递推段逐块串行同步链与三段硬边界，带宽未饱和
