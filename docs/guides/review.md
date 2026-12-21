# 单算子 PR 评审规范

提交步骤见 [CONTRIBUTING.md](../../CONTRIBUTING.md)，Agent 的工作边界见 [AGENTS.md](../../AGENTS.md)。评审时请核实以下证据。

## 变更范围

- 每个算子 PR 只涉及一个算子。分支名用 `feat/op-<算子名>-<简述>`，目标为 `Teeeio/advanced_compiler_agent` 的 `team`。禁止直接推送 `team`、`main` 或[上游仓库](https://github.com/xiaolv-667/advanced_compiler_agent)。
- 框架和文档维护单独提 PR。保留 `main` 上游基线及旧实验。原有 `MANIFEST.yaml`、验收报告和总表用于追溯，不能代替新实验的逐例证据。不要手改 `reports/` 的生成文件。
- 新实验写入 `operators/<算子名>/experiments/<实验ID>/`。在 [PR 描述](../../.github/PULL_REQUEST_TEMPLATE.md)列清改动、复现命令和未验证范围。

## 五份文件怎样核对

| 文件 | 评审重点 |
|---|---|
| `experiment.yaml` | 算子、实验 ID 与路径一致。基线和候选版本能定位到实际测量的代码。 |
| `environment.json` | 记录实际硬件和工具链。核对芯片型号、软件版本和计时条件，删去凭据及敏感信息。 |
| `results.jsonl` | 逐例对照原始记录。不得漏报失败、跳过或未测用例，不用零或汇总值填补缺测。 |
| `experience.yaml` | 写明尝试、适用条件、证据和局限。保留无收益或回退的结果。 |
| `report.md` | 由脚本生成，核对覆盖范围、指标单位和结论，修正数据后重新生成。 |

## 评审结论

同一用例比较收益前，核对输入形状、数据类型、环境和计时方法。区分 GPU 对照与本地参考、设备忙碌时间与事件计时、MFU 与 MBU。条件不同的结果分列说明，禁止据此宣称加速。

按[组员上手](quickstart.md)运行报告生成和提交校验，附实际结果。核对批量入口的逐项结果和实际样本，缺失入口的用例仍属未验证。脚本通过或 PR 合并均不自动完成真机验收、性能豁免或生产知识库准入。
