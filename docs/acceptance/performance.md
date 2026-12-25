# 性能标准（历史交付包）

> 以下分类线、数据采集和文件路径用于追溯旧交付包。新提交先查[算子一览](../guides/catalog.md)与[分阶段规则](../guides/stages.md)。按官方用例等权平均该算子的主指标，提交时不要改写旧清单。
>
> 原协议对性能区分直接达标和豁免达标，定义与公式见 [metrics.md](metrics.md)。

## 1. 判定线

| 算子类别 | MFU 达标线 |
|---|---|
| 稀疏 CV（稀疏卷积类） | **> 50%** |
| CV（卷积类） | **> 80%** |
| 其余（GEMM / Attention / Elementwise / Norm 等） | **> 90%** |

未过线 → 豁免路径：评估分析报告 + 与库上调优算子持平（口径见 [metrics.md](metrics.md) 第 5 节）。

## 2. 逐算子对应关系

[算子总表](../../reports/README.md)列出每个算子的 MFU、分类线和差值。分类取自 `operators/<算子名>/MANIFEST.yaml` 的 `category`，生成总表和单次实验报告时共用[阈值配置](mfu_targets.json)。汇总值不能替代同输入、同设备和同协议的逐例判断。

## 3. 数据采集

- MFU + MBU 双统计，3 次取中位数，保留原始值；
- MFU：`benchmarks/ops/bench_*.py` + `benchmarks/ascend/runner.py` / `timing.py`；
- MBU：`benchmarks/ascend/profile_parser.py`（msprof 实测读写字节）+
  `benchmarks/hardware/memory`（950PR 带宽规格）+
  `scripts/validate_roofline_bytes.py`（字节数口径）；
- 结果落位：`operators/<算子>/perf/`（json/csv + 曲线图），
  摘要字段填进 `MANIFEST.yaml` 的 `perf` 字段。

## 4. 对比基准（豁免路径用）

- 对比对象：TileOPs 库上该算子的 GPU 调优参考实现；
- 持平 = 加速比 ≥ 1.0×（同 shape / 同 dtype / 同输入，3 次中位数）；
- 必标 GPU 型号 / 950PR 双硬件规格与软件版本。
