# 实验模板

已有算子开新实验时，复制四份输入到 `operators/<算子名>/experiments/<实验ID>/`。

1. [experiment.yaml](experiment.yaml) 固定版本、证据和用例集合。
2. [environment.json](environment.json) 填写硬件、软件和测量协议。
3. [results.jsonl](results.jsonl) 保留两版原始耗时、未执行和失败用例。
4. [experience.yaml](experience.yaml) 记录假设、实际观察、适用范围和复验条件。

`report.md` 由脚本生成。详见[提交指南](../CONTRIBUTING.md)。只有新增算子时才使用 [operator/](operator/)。
