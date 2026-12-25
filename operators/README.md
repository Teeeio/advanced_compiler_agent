# 算子交付包

[当前团队进度](https://github.com/Teeeio/advanced_compiler_agent/blob/stage-reports/reports/README.md) · [75 算子一览](../docs/guides/catalog.md) · [分阶段提交](../CONTRIBUTING.md) · [Agent 任务卡](../docs/guides/agent-task.md)

每个子目录对应一个算子。先看 `<算子名>/submission/` 的当前版本，例如 [Amax 优化中](AmaxFwdOp/submission/)和 [FusedMoE 验收候选](FusedMoEFwdOp/submission/)。首次提交时按[阶段规则](../docs/guides/stages.md)初始化目录，后续在同一目录更新。不要覆盖原内核快照、历史样本或旧实验。

## 历史证据

在[旧申报总表](../reports/README.md)和[豁免原因](../reports/gaps.md)定位任务后，从 `MANIFEST.yaml` 找到原报告。按[复现指南](../docs/reproduce.md)核对实际加载的源码、用例集合、参考实现和设备环境。历史交付的完整程度不同，缺失证据的项目保留待核状态。

| 范围 | 示例 |
|---|---|
| 源码版本与来源 | [MinP 内核快照](MinPMaskFwdOp/kernel/) |
| 正确性与精度 | [本机正确性结果](MinPMaskFwdOp/evidence/correctness.json)和 [GPU 对照状态](MinPMaskFwdOp/precision/status.json)需分开阅读 |
| 性能证据 | [DSA 原始测量](DSADenseFwdOp/perf/perf.json)区分连续和事件计时。清单申报直接达标，17 例中两种计时分别只有 11 例和 8 例超过 50% MFU。 |
| 历史归档 | [按日期查看](../reports/runs/)，原报告中的旧路径见[对照表](../archive/) |

旧版 `experiments/<实验ID>/` 只用于追溯原实验。
