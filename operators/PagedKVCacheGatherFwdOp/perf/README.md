# 性能

- MFU：`0.002558`（0.256%）
- MBU：`0.9226`（92.26%）
- 达标线：`0.9`
- 是否达标：`true（豁免达标，MBU ≥ 90%）`
- 判据：访存受限型按 MBU
- 口径：v3 净冷（512 MiB fp16 读扫描、kernel-only 中位、HBM 1.6T、按单元/dtype 分母、全 case 时间加权）
- 逐 case：`per_case.json`
- 数据源：`reports/PagedKVCacheGatherFwdOp-生产版v3重测-20261216.md`
- 说明：访存受限型；v3 净冷 MBU 92.26%（3 组会话）≥ 90%，按 MBU 判据豁免达标
