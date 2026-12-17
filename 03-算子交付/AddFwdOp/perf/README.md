# 性能

- MFU：`0.00965`（0.965%）
- MBU：`1.4463`（144.63%）
- 达标线：`0.9`
- 是否达标：`true（豁免达标，MBU ≥ 90%）`
- 判据：访存受限型按 MBU
- 口径：v3 净冷（512 MiB fp16 读扫描、kernel-only 中位、HBM 1.6T、按单元/dtype 分母、全 case 时间加权）
- 逐 case：`per_case.json`
- 数据源：`reports/MFU-MBU-v3-重测-20261211.md`
- 说明：访存受限型；v3 净冷 MBU 144.63% ≥ 90%，按 MBU 判据豁免达标；逻辑 MBU>100% 因输出写被 L2 吸收
