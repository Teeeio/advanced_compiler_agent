# 性能

- MFU：`0.00061`（0.061%）
- MBU：`0.0404`（4.04%）
- 达标线：`0.9`
- 是否达标：`false`
- 判据：访存受限型按 MBU
- 口径：v3 净冷（512 MiB fp16 读扫描、kernel-only 中位、HBM 1.6T、按单元/dtype 分母、全 case 时间加权）
- 逐 case：`per_case.json`
- 数据源：`reports/MHCPost-深度诊断底料包-20261211/report.md`
- 说明：极小访存/时延型；v3 净冷 MBU 4.04% < 90%；launch floor 主导，实际搬运量极小
