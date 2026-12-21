# 性能

- MFU：`0.01165`（1.165%）
- MBU：`0.1969`（19.69%）
- 达标线：`0.9`
- 是否达标：`false`
- 判据：访存受限型按 MBU
- 口径：v3 净冷（512 MiB fp16 读扫描、kernel-only 中位、HBM 1.6T、按单元/dtype 分母、全 case 时间加权）
- 数据源：`reports/TopP-深度诊断底料包-20261208/opt_deep_20261214/v8_topp_v8_report.md`
- 逐 case：`per_case.json`
- 说明：访存受限型；v3 净冷 MBU 19.69% < 90%；每行 3～4 遍全词表扫描+逐位门禁，实际流量 2～4× 理想下限
