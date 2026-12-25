# 实验模板（历史协议）

**75 算子的新提交**请按[分阶段规则](../docs/guides/stages.md)使用 `--init` 或更新原有 `submission/`。以下四份模板只用于复现旧版 `operators/<算子名>/experiments/<实验ID>/`。

1. [experiment.yaml](experiment.yaml) 固定版本、证据和用例集合。
2. [environment.json](environment.json) 填写硬件、软件和测量协议。
3. [results.jsonl](results.jsonl) 保留两版原始耗时、未执行和失败用例。
4. [experience.yaml](experience.yaml) 记录假设、实际观察、适用范围和复验条件。

旧版 `report.md` 由脚本生成，详见 [MinP 历史复算](https://github.com/Teeeio/advanced_compiler_agent/pull/1)。只有新增算子时才使用 [operator/](operator/)。
