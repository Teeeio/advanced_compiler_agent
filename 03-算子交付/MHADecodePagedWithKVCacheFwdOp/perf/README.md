# 性能

- MFU：`0.028845`（2.885%）
- MBU：`0.793321`（79.33%）
- 达标线：`0.9`
- 是否达标：`false`
- 判据：访存受限型按 MBU
- 口径：v3 净冷（512 MiB fp16 读扫描、kernel-only 中位、HBM 1.6T、按单元/dtype 分母、全 case 时间加权）
- 数据源：`reports/MHA-深度诊断底料包-20261208/mha_opt_v6_report.md`
- 逐 case：`per_case.json`
- 说明：访存受限型；v3 净冷 MBU 79.33% < 90%；b16 96.44% 贴墙，小用例受启动/波次地板限制
