# 算子交付包

[按性能差距和负责人查找算子](../reports/README.md) · [查看申报未达标与豁免原因](../reports/gaps.md) · [复现指南](../docs/reproduce.md)

每个子目录对应一个算子。接手时从 `MANIFEST.yaml` 找到原报告，核对实际加载的源码、用例集合、参考实现和设备环境。历史交付的完整程度不同，缺失证据的项目保留待核状态。

| 范围 | 示例 |
|---|---|
| 源码版本与来源 | [MinP 内核快照](MinPMaskFwdOp/kernel/) |
| 正确性与精度 | [本机正确性结果](MinPMaskFwdOp/evidence/correctness.json)和 [GPU 对照状态](MinPMaskFwdOp/precision/status.json)需分开阅读 |
| 性能证据 | [DSA 原始测量](DSADenseFwdOp/perf/perf.json)区分连续和事件计时。清单申报直接达标，17 例中两种计时分别只有 11 例和 8 例超过 50% MFU。 |
| 历史归档 | [按日期查看](../reports/runs/)，原报告中的旧路径见[对照表](../archive/) |

新一轮优化单独写入 `<算子名>/experiments/<实验ID>/`，附上[五份提交文件](../CONTRIBUTING.md)。不要覆盖已有内核快照、历史样本或旧实验。
