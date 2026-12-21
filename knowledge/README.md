# 算子经验

[团队经验汇总](field-notes.md)保留原团队的调优记录，供查找相似形状、算子和硬件条件。使用前需核对对应版本和证据。历史条目未经本次重构逐项复验。

每次实验将[候选经验](../templates/experience.yaml)与 `results.jsonl`、`environment.json` 和 `report.md` 放在同一个实验目录。提交时记录观察到的收益与回退、适用条件、已知反例和下一次复验方法。

[MinP 示例 PR](https://github.com/Teeeio/advanced_compiler_agent/pull/1)展示了整体加速但仍未过线的情况。新经验保留 `pending_validation`，本仓尚未接入自动复验与生产准入。
