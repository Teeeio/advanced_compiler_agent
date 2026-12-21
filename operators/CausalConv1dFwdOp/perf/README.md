# 性能

- MFU：`0.04111`（4.111%）
- MBU：`0.6084`（60.84%）
- 达标线：`0.9`
- 是否达标：`false`
- 判据：访存受限型按 MBU
- 口径：v3 净冷（512 MiB fp16 读扫描、kernel-only 中位、HBM 1.6T、按单元/dtype 分母、全 case 时间加权）
- 数据源：`reports/MFU-MBU-v3-重测-20261211.md`
- 逐 case：`per_case.json`
- 说明：访存受限型；v3 净冷 MBU 60.84% < 90%；瓶颈是向量依赖链/32 寄存器，不是 HBM 总带宽
