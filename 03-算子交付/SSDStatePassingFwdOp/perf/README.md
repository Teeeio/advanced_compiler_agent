# 性能

- MFU：`0.0108`（1.080%）
- MBU：`0.8238`（82.38%）
- 达标线：`0.9`
- 是否达标：`false`
- 判据：访存受限型按 MBU
- 口径：v3 净冷（512 MiB fp16 读扫描、kernel-only 中位、HBM 1.6T、按单元/dtype 分母、全 case 时间加权）
- 逐 case：`per_case.json`
- 数据源：`reports/SSDStatePassingFwd-深度诊断底料包-20261210/REPORT.md §22`
- 说明：访存受限型；v3 净冷 MBU 82.38% < 90%；主路径 95.17%，差距来自 4×1.3B 固定发射/DMA 与 flat 尾核不均
