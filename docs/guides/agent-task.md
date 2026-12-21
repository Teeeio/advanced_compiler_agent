# 给 Agent 的单算子任务卡

将尖括号内容替换后发送给 Agent。授权范围只填已获准的操作。提交要求见[团队提交规范](review.md)。

```text
算子名和负责人  <算子名> / <负责人>
实验 ID 和目标  <实验ID> / <要验证的问题>
基线和候选版本  <代码来源、提交或补丁>
用例与证据位置  <用例范围、已有原始记录路径>
允许的操作      <允许改动的文件、执行环境、是否允许用卡及发布分支或 PR>

先读仓库根目录 AGENTS.md 和 CONTRIBUTING.md。确认工作分支从 Teeeio/advanced_compiler_agent 的 team 派生，名称为 feat/op-<算子名>-<简述>。main 是上游基线。发现仓库、分支或授权不符时，指出具体差异，暂停受影响的操作。

只处理指定算子。在 operators/<算子名>/experiments/<实验ID>/ 建立本次记录，按 templates/ 填写 experiment.yaml、environment.json、results.jsonl 和 experience.yaml。保留失败与未测项。区分读取历史数据、离线复算和本次真机实测，禁止把模板样例当实测结果。

在仓库根目录依次执行，将 <实验目录> 换成上述实际路径。
python scripts/generate_report.py <实验目录>
python scripts/check_submission.py <实验目录>

核对 report.md 与逐例记录。回复改动文件、执行命令及结果、结论依据和未解决的问题。结构校验通过不代表完成验收或知识库准入。

只有得到发布授权才发布功能分支或创建 PR，目标为 Teeeio/advanced_compiler_agent 的 team。不得直推 team、main 或上游仓库，不自行合并。
```
