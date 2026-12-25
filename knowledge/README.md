# 算子经验

[团队经验汇总](field-notes.md)保留原团队的调优记录，供查找相似形状、算子和硬件条件。使用前需核对对应版本和证据。历史条目未经本次重构逐项复验。

新提交按[阶段规则](../docs/guides/stages.md)在 `operators/<算子名>/submission/experience.md` 记录方法、用例、观察到的收益与回退、适用条件和下一次复验方法。S1 至 S3 允许暂缺，S4 必填。参考 [四段模板](../scripts/stages/templates/experience.md) 和 [Amax 经验](../operators/AmaxFwdOp/submission/experience.md)。历史实验曾使用 [YAML 模板](../templates/legacy/experience.yaml)，无需重复提交两份。

[MinP 示例 PR](https://github.com/Teeeio/advanced_compiler_agent/pull/1)展示了整体加速但仍未过线的情况。新经验保留 `pending_validation`，本仓尚未接入自动复验与生产准入。
